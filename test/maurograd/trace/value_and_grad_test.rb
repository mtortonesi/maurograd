require "ir_gradcheck"

# Maurograd.value_and_grad and Maurograd.grad's function form: the
# gradients of functions, compiled, against eager Maurograd.grad, bit for
# bit (on MLX, within a few ulps for pow, log1p and normal draws: see
# IRGradCheck#mlx_inexact?).
describe "Maurograd.value_and_grad" do
  include IRGradCheck

  let(:w) { Maurograd::Tensor.new(ir_input([4, 3], :normal, :f32, 1)) }
  let(:b) { Maurograd::Tensor.new(ir_input([3], :normal, :f32, 2)) }
  let(:x) { Maurograd::Tensor.new(ir_input([5, 4], :normal, :f32, 3)) }
  let(:y) { Maurograd::Tensor.new(ir_input([5, 3], :normal, :f32, 4)) }

  def mse(w, b, x, y) = Maurograd::Losses::MSE.apply(x.matmul(w) + b, y)

  # Eager: the value and Maurograd.grad of the arguments at nums.
  def eager(f, args, nums)
    args = args.each_with_index.map { |a, i| nums.include?(i) ? Maurograd::Tensor.new(a.data, requires_grad: true, backend: a.backend) : a }
    value = f.call(*args)
    inputs = nums.map { |i| args[i] }
    grads = Maurograd.grad(value, inputs, allow_unused: true).zip(inputs).map do |g, t|
      g ? g.to_host : Maurograd::CPU.zeros(t.shape, t.dtype)
    end
    [value.to_host, grads]
  end

  # Every gradient rule's case: sum_k <cotangent_k, result_k> of the op,
  # differentiated with respect to its float operands (the cotangents are
  # arguments too, not differentiated).
  IRGradCheck.cases.each_with_index do |(name, inputs, attrs, dtype), i|
    [[:cpu, dtype || :f64], [:ruby, dtype || :f64], [:mlx, :f32]].each do |backend, dt|
      next if backend == :mlx && attrs[:dtype] == :f64

      it "differentiates #{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend} (#{dt}) as eager".squeeze(" ") do
        skip_unless_backend(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
        f = ir_function(name, arrays, attrs)
        cotangents = f.returns.each_with_index.map { |v, k| v.type.float? ? ir_input(v.shape, :normal, v.dtype, (100 * i) + 50 + k) : nil }
        args = (arrays + cotangents.compact).map { |a| Maurograd::Tensor.new(a, backend: backend) }
        n = arrays.size
        nums = (0...n).select { |j| arrays[j].dtype != :i32 }
        body = lambda do |*xs|
          e = Maurograd::Eager.emitter(xs.first.backend)
          results = Array(e.emit(name, *xs.first(n), **attrs))
          cts = xs.drop(n)
          results.select { |r| r.dtype != :i32 }.zip(cts).map { |r, ct| e.reduce_sum(e.mul(r, ct)) }.reduce { |s, t| e.add(s, t) }
        end
        compiled = Maurograd.value_and_grad(argnums: nums, &body)
        value, grads = compiled.call(*args)
        expect_matching([value.to_host, grads.map(&:to_host)], eager(body, args, nums), inexact: mlx_inexact?(compiled.traces.last))
      end
    end
  end

  it "gives the value and one gradient, or an Array of them, as eager" do
    f = method(:mse)
    value, dw = Maurograd.value_and_grad(&f).call(w, b, x, y)
    expect([value.to_host, [dw.to_host]]).to be == eager(f, [w, b, x, y], [0])
    expect(value.requires_grad).to be == false
    value, grads = Maurograd.value_and_grad(argnums: [1, 0], &f).call(w, b, x, y)
    expect([value.to_host, grads.map(&:to_host)]).to be == eager(f, [w, b, x, y], [1, 0])
  end

  it "traces once per argument types" do
    compiled = Maurograd.value_and_grad(argnums: [0, 1], &method(:mse))
    3.times { compiled.call(w, b, x, y) }
    expect(compiled.trace_count).to be == 1
    x3 = Maurograd::Tensor.new(ir_input([2, 4], :normal, :f32, 5))
    y3 = Maurograd::Tensor.new(ir_input([2, 3], :normal, :f32, 6))
    value, grads = compiled.call(w, b, x3, y3)
    expect([value.to_host, grads.map(&:to_host)]).to be == eager(method(:mse), [w, b, x3, y3], [0, 1])
    expect(compiled.trace_count).to be == 2
  end

  it "doesn't differentiate Tensors it closes over, nor touch their .grad" do
    model = Maurograd::Layers::Linear.new(4, 3)
    f = ->(xs, ys) { Maurograd::Losses::MSE.apply(model.call(xs), ys) }
    value, dx = Maurograd.value_and_grad(&f).call(x, y)
    expect([value.to_host, [dx.to_host]]).to be == eager(f, [x, y], [0])
    expect(model.parameters.map(&:grad)).to be == [nil, nil]
  end

  it "gives zeros for arguments the value doesn't depend on" do
    f = ->(a, c) { a.sum }
    c = Maurograd::Tensor.new(ir_input([2, 2], :normal, :f64, 7))
    _, (da, dc) = Maurograd.value_and_grad(argnums: [0, 1], &f).call(w, c)
    expect(da.to_host).to be == eager(f, [w, c], [0])[1].first
    expect(dc.to_host.to_a).to be == [[0.0, 0.0], [0.0, 0.0]]
    expect(dc.dtype).to be == :f64
    _, dw = Maurograd.value_and_grad { |a| (a * 0.0).sum.detach }.call(w)
    expect(dw.to_host.to_a).to be == Array.new(4) { [0.0] * 3 }
  end

  it "returns what the block gives besides its value, with has_aux" do
    f = ->(a, xs) { [(xs.matmul(a)**2).mean, {out: xs.matmul(a), n: 2}] }
    (value, aux), da = Maurograd.value_and_grad(has_aux: true, &f).call(w, x)
    expect(value.to_host).to be == (x.matmul(w)**2).mean.to_host
    expect(aux[:out].to_host).to be == x.matmul(w).to_host
    expect(aux[:n]).to be == 2
    expect(da.to_host).to be == eager(->(a, xs) { f.call(a, xs).first }, [w, x], [0])[1].first
    expect { Maurograd.value_and_grad(has_aux: true) { |a| a.sum }.call(w) }.to raise_exception(ArgumentError, message: be =~ /returns \[value, aux\]/)
  end

  it "has a gradient-only form, Maurograd.grad with a block" do
    f = method(:mse)
    dw, db = Maurograd.grad(argnums: [0, 1], &f).call(w, b, x, y)
    expect([dw, db].map(&:to_host)).to be == eager(f, [w, b, x, y], [0, 1])[1]
    expect(Maurograd.grad(&f).call(w, b, x, y).to_host).to be == eager(f, [w, b, x, y], [0])[1].first
    grads, aux = Maurograd.grad(has_aux: true) { |a| [a.sum, 3] }.call(w)
    expect([grads.shape, aux]).to be == [[4, 3], 3]
    # The other form stays.
    wt = Maurograd::Tensor.new(w.data, requires_grad: true)
    expect(Maurograd.grad((wt * wt).sum, wt).to_host).to be == (w * 2.0).to_host
    expect { Maurograd.grad(wt) }.to raise_exception(ArgumentError, message: be =~ /expected 2/)
    expect { Maurograd.grad(wt) { |a| a.sum } }.to raise_exception(ArgumentError, message: be =~ /takes only/)
  end

  it "trains a model written as a function of its weights, as eager" do
    compiled = Maurograd.value_and_grad(argnums: [0, 1], &method(:mse))
    eager_step = lambda do |wk, bk|
      wk, bk = [wk, bk].map { |t| Maurograd::Tensor.new(t.data, requires_grad: true) }
      value = mse(wk, bk, x, y)
      [value, Maurograd.grad(value, [wk, bk])]
    end
    runs = [compiled.method(:call), ->(wk, bk, _x, _y) { eager_step.call(wk, bk) }].map do |step|
      params = [w, b]
      losses = 3.times.map do
        value, grads = step.call(*params, x, y)
        params = params.zip(grads).map { |p, g| (p - (g * 0.1)).detach }
        value.to_host
      end
      [losses, params.map(&:to_host)]
    end
    expect(runs.first).to be == runs.last
  end

  it "runs inside compiled code" do
    inner = Maurograd.grad { |a| (a**2).sum }
    outer = Maurograd.compile { |a| inner.call(a) * 2.0 }
    expect(outer.call(w).to_host).to be == (w * 2.0 * 2.0).to_host
    expect(inner.trace_count).to be == 0
  end

  it "runs on other backends" do
    %i[ruby mlx].each do |backend|
      next unless backend == :ruby || IRKernelCheck.mlx?

      args = [w, b, x, y].map { |t| Maurograd::Tensor.new(t.data, backend: backend) }
      value, grads = Maurograd.value_and_grad(argnums: [0, 1], &method(:mse)).call(*args)
      expect(value.backend).to be == Maurograd::Backends.fetch(backend)
      expect([value.to_host, grads.map(&:to_host)]).to be == eager(method(:mse), args, [0, 1])
    end
  end

  it "refuses what it can't differentiate" do
    expect { Maurograd.value_and_grad(argnums: -1) {} }.to raise_exception(ArgumentError, message: be =~ /argnums must be/)
    expect { Maurograd.value_and_grad(argnums: [0, 0]) {} }.to raise_exception(ArgumentError, message: be =~ /argnums must be/)
    expect { Maurograd.value_and_grad }.to raise_exception(ArgumentError, message: be =~ /a block is needed/)
    expect { Maurograd.value_and_grad(argnums: 2) { |a| a.sum }.call(w) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
    expect { Maurograd.value_and_grad { |a| a.sum }.call(Maurograd::Tensor.new(Maurograd::CPU.array([1, 2], :i32))) }
      .to raise_exception(ArgumentError, message: be =~ /only float arguments/)
    expect { Maurograd.value_and_grad { |a| a * 2.0 }.call(w) }.to raise_exception(ArgumentError, message: be =~ /one element, got \[4, 3\]/)
  end
end
