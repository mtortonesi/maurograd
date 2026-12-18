require "ir_kernel_check"

# The optimizers' update functions: traced into IR functions and
# interpreted, they give what they give eagerly (with the per-step scalars
# as the functions' inputs), on CPU, Ruby and MLX; they leave their inputs alone;
# and the optimizers built on them keep each parameter's dtype.
describe Maurograd::Optim::Updates do
  include IRKernelCheck

  ir = Maurograd::IR
  u = Maurograd::Optim::Updates
  f32 = ->(shape) { ir::Type.new(shape, :f32) }
  scalar = f32.call([])

  # [label, IR params, the update (b, *values), input kinds]
  cases = [
    ["sgd", {p: f32.call([3, 4]), g: f32.call([3, 4]), lr: scalar},
      ->(b, p, g, lr) { u.sgd(b, p, g, lr: lr).first }],
    ["sgd with momentum and weight decay, first step", {p: f32.call([3, 4]), g: f32.call([3, 4])},
      ->(b, p, g) { u.sgd(b, p, g, lr: 0.1, momentum: 0.9, weight_decay: 0.01) }],
    ["sgd with momentum", {p: f32.call([3, 4]), g: f32.call([3, 4]), v: f32.call([3, 4]), lr: scalar},
      ->(b, p, g, v, lr) { u.sgd(b, p, g, v, lr: lr, momentum: 0.9) }],
    ["adam, first step", {p: f32.call([5]), g: f32.call([5]), s: scalar, c: scalar},
      ->(b, p, g, s, c) { u.adam(b, p, g, nil, nil, step_size: s, eps: c, beta1: 0.9, beta2: 0.999) }],
    ["adam with weight decay", {p: f32.call([2, 3]), g: f32.call([2, 3]), m: f32.call([2, 3]), v: f32.call([2, 3]), s: scalar},
      ->(b, p, g, m, v, s) { u.adam(b, p, g, m, v, step_size: s, eps: 1e-6, beta1: 0.8, beta2: 0.99, weight_decay: 0.1) }],
    ["adam, every hyperparameter a value", {p: f32.call([4]), g: f32.call([4]), m: f32.call([4]), v: f32.call([4]),
                                            s: scalar, e: scalar, b1: scalar, b2: scalar, wd: scalar},
      ->(b, p, g, m, v, s, e, b1, b2, wd) { u.adam(b, p, g, m, v, step_size: s, eps: e, beta1: b1, beta2: b2, weight_decay: wd) }],
    ["ema", {a: f32.call([4]), p: f32.call([4])}, ->(b, a, p) { u.ema(b, a, p, decay: 0.95) }]
  ]

  %i[cpu ruby mlx].each do |backend|
    cases.each_with_index do |(label, params, update), i|
      it "#{label}: traced and interpreted as eagerly (#{backend})" do
        skip_unless_backend(backend)
        bk = Maurograd::Backends.fetch(backend)
        # Second moments are non-negative; scalars positive.
        arrays = params.each_with_index.map do |(name, type), j|
          kind = (name == :v || type.shape.empty?) ? :positive : :normal
          ir_input(type.shape, kind, :f32, (10 * i) + j)
        end
        f = ir::Builder.function(:update, **params) { |b, *values| Array(update.call(b, *values)).compact }
        traced = ir::Interpreter.run(f, arrays.map { |a| bk.from(a) }, backend: backend)

        before = arrays.map(&:dup)
        tensors = arrays.map { |a| Maurograd::Tensor.new(a, backend: backend) }
        eager = Array(update.call(Maurograd::Eager.emitter(backend), *tensors)).compact
        expect(eager.size).to be == traced.size
        eager.zip(traced).each { |t, o| expect(rel_err(t.data, o)).to be <= 1e-6 }
        expect(tensors.map(&:to_host)).to be == before
      end
    end
  end

  it "has Adam's update, with the bias corrections of step t" do
    p, g, m, v = [[0.5, -1.0], [0.2, 0.3], [0.01, -0.02], [0.001, 0.004]].map { |a| Maurograd::CPU.array(a, :f64) }
    lr, beta1, beta2, eps, t = 0.01, 0.9, 0.999, 1e-8, 3
    scalars = u.adam_scalars(lr: lr, beta1: beta1, beta2: beta2, eps: eps, t: t)
    e = Maurograd::Eager.emitter(Maurograd.backend)
    out = u.adam(e, *[p, g, m, v].map { |a| Maurograd::Tensor.new(a) }, **scalars, beta1: beta1, beta2: beta2).map(&:to_host)

    m2 = (m * beta1) + (g * (1 - beta1))
    v2 = (v * beta2) + (g * g * (1 - beta2))
    p2 = p - (m2 / (1 - (beta1**t)) * lr / (Maurograd::CPU.sqrt(v2 / (1 - (beta2**t))) + eps))
    [p2, m2, v2].zip(out).each { |want, got| expect(host_values(got - want).map(&:abs).max).to be < 1e-12 }
  end

  it "keeps a float64 parameter float64 in SGD and Adam" do
    [Maurograd::Optim::SGD.new([], momentum: 0.9), Maurograd::Optim::Adam.new([])].each do |opt|
      w = Maurograd::Tensor.new(Maurograd::CPU.array([1.0, 2.0], :f64), requires_grad: true)
      opt.params << w
      2.times do
        w.grad = Maurograd::CPU.array([0.5, -0.5], :f64)
        opt.step
      end
      expect(w.dtype).to be == :f64
    end
  end

  it "updates float32 and float64 parameters in one step, each with scalars of its dtype" do
    [Maurograd::Optim::SGD.new([], momentum: 0.9, weight_decay: 0.1), Maurograd::Optim::Adam.new([], weight_decay: 0.1)].each do |opt|
      ws = %i[f32 f64 f32].map { |dt| Maurograd::Tensor.new(Maurograd::CPU.array([1.0, 2.0], dt), requires_grad: true) }
      opt.params.concat(ws)
      ws.each { |w| w.grad = Maurograd::CPU.cast(cpu([0.5, -0.5]), w.dtype) }
      opt.step
      expect(ws.map(&:dtype)).to be == [:f32, :f64, :f32]
      expect(rel_err(ws[0], ws[1])).to be < 1e-6
    end
  end

  it "rejects a gradient of another dtype than its parameter's" do
    [Maurograd::Optim::SGD, Maurograd::Optim::Adam].each do |klass|
      w = Maurograd::Tensor.new([1.0], requires_grad: true)
      w.grad = Maurograd::CPU.array([1.0], :f64)
      expect { klass.new([w]).step }.to raise_exception(ArgumentError, message: be(:include?, "operand dtypes differ"))
    end
  end
end
