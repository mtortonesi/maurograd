require "ir_gradcheck"

# The Ruby compositions (IR::Compositions), traced and interpreted, against
# the eager Tensor methods, layers and losses: the same results, and the same
# gradients (through IR.vjp) for random cotangents, on CPU, Ruby and MLX
# (f32).
# Then their gradients against finite differences, in f64 on the CPU.
describe Maurograd::IR::Compositions do
  include IRGradCheck

  ir = Maurograd::IR
  c = Maurograd::IR::Compositions

  normal = ->(*shapes) { shapes.map { |s| [s, :normal] } }
  ce = Maurograd::Losses::CrossEntropyWithLogits

  # [label, [[shape, kind], ...], composition (b, *values), eager (*tensors), float inputs to compare gradients of]
  cases = [
    ["mean", normal.call([2, 3, 4]), ->(b, x) { c.mean(b, x) }, ->(x) { x.mean }],
    ["mean axis: [0, 2], keepdims", normal.call([2, 3, 4]), ->(b, x) { c.mean(b, x, axis: [0, 2], keepdims: true) }, ->(x) { x.mean(axis: [0, 2], keepdims: true) }],
    ["mean axis: -1", normal.call([2, 3, 4]), ->(b, x) { c.mean(b, x, axis: -1) }, ->(x) { x.mean(axis: -1) }],
    ["sigmoid", normal.call([3, 4]), ->(b, x) { c.sigmoid(b, x) }, ->(x) { x.sigmoid }],
    ["silu", normal.call([3, 4]), ->(b, x) { c.silu(b, x) }, ->(x) { x.silu }],
    ["softplus", normal.call([3, 4]), ->(b, x) { c.softplus(b, x) }, ->(x) { x.softplus }],
    ["log_sigmoid", normal.call([3, 4]), ->(b, x) { c.log_sigmoid(b, x) }, ->(x) { x.log_sigmoid }],
    ["leaky_relu", normal.call([3, 4]), ->(b, x) { c.leaky_relu(b, x, negative_slope: 0.2) }, ->(x) { x.leaky_relu(negative_slope: 0.2) }],
    ["clamp", normal.call([3, 4]), ->(b, x) { c.clamp(b, x, min: -0.5, max: 0.7) }, ->(x) { x.clamp(min: -0.5, max: 0.7) }],
    ["clamp min:", normal.call([3, 4]), ->(b, x) { c.clamp(b, x, min: 0.1) }, ->(x) { x.clamp(min: 0.1) }],
    ["clamp max:", normal.call([3, 4]), ->(b, x) { c.clamp(b, x, max: 0.1) }, ->(x) { x.clamp(max: 0.1) }],
    ["softmax", normal.call([3, 4]), ->(b, x) { c.softmax(b, x) }, ->(x) { x.softmax }],
    ["softmax axis: 0", normal.call([3, 4]), ->(b, x) { c.softmax(b, x, axis: 0) }, ->(x) { x.softmax(axis: 0) }],
    ["linear", normal.call([5, 3], [4, 3], [4]), ->(b, x, w, bias) { c.linear(b, x, w, bias) }, ->(x, w, bias) { x.linear(w, bias) }],
    ["linear without bias", normal.call([5, 3], [4, 3]), ->(b, x, w) { c.linear(b, x, w) }, ->(x, w) { x.linear(w) }],
    ["flatten", normal.call([2, 3, 2, 2]), ->(b, x) { c.flatten(b, x) }, ->(x) { x.flatten }],
    ["swapaxes", normal.call([2, 3, 4]), ->(b, x) { c.swapaxes(b, x) }, ->(x) { x.transpose }],
    ["swapaxes 0, 2", normal.call([2, 3, 4]), ->(b, x) { c.swapaxes(b, x, 0, 2) }, ->(x) { x.transpose(0, 2) }],
    ["chunk", normal.call([2, 7]), ->(b, x) { c.chunk(b, x, 3, axis: 1) }, ->(x) { x.chunk(3, axis: 1) }],
    ["chunk exact", normal.call([4, 3]), ->(b, x) { c.chunk(b, x, 2) }, ->(x) { x.chunk(2) }],
    ["upsample2d", normal.call([2, 3, 2, 3]), ->(b, x) { c.upsample2d(b, x, 3) }, ->(x) { x.upsample2d(3) }],
    ["batchnorm2d_eval", [[[2, 3, 2, 2], :normal], [[3], :normal], [[3], :normal], [[3], :normal], [[3], :positive]],
      ->(b, x, gamma, beta, m, v) { c.batchnorm2d_eval(b, x, gamma, beta, m, v, eps: 1e-3) },
      lambda do |x, gamma, beta, m, v|
        bn = Maurograd::Layers::BatchNorm2D.new(3, eps: 1e-3).eval
        bn.gamma, bn.beta, bn.running_mean, bn.running_var = gamma, beta, m.data, v.data
        bn.call(x)
      end,
      [0, 1, 2]],
    ["mse", normal.call([3, 4], [3, 4]), ->(b, p, t) { c.mse(b, p, t) }, ->(p, t) { Maurograd::Losses::MSE.apply(p, t) }],
    ["bce", [[[3, 4], :unit], [[3, 4], :unit]], ->(b, p, t) { c.bce(b, p, t) }, ->(p, t) { Maurograd::Losses::BCE.apply(p, t) }],
    ["bce_with_logits", [[[3, 4], :normal], [[3, 4], :unit]], ->(b, z, t) { c.bce_with_logits(b, z, t) },
      ->(z, t) { Maurograd::Losses::BCEWithLogits.apply(z, t) }],
    ["bce_with_logits reduction: :sum", [[[3, 4], :normal], [[3, 4], :unit]], ->(b, z, t) { c.bce_with_logits(b, z, t, reduction: :sum) },
      ->(z, t) { Maurograd::Losses::BCEWithLogits.apply(z, t, reduction: :sum) }],
    ["cross_entropy_with_logits, indices", [[[5, 4], :normal], [[5], [:indices, 4]]], ->(b, z, t) { c.cross_entropy_with_logits(b, z, t) },
      ->(z, t) { ce.apply(z, t) }, [0]],
    # Rows summing to 1: today's backward, (softmax - target) / N, assumes
    # it; the composition's gradient also holds for other targets (checked
    # against finite differences below with targets that don't).
    ["cross_entropy_with_logits, probabilities", [[[5, 4], :normal], [[5, 4], :rows]], ->(b, z, t) { c.cross_entropy_with_logits(b, z, t) },
      ->(z, t) { ce.apply(z, t) }]
  ]

  # The IR function of a composition, for inputs (host arrays).
  build = lambda do |composition, arrays|
    params = arrays.each_with_index.to_h { |a, j| [:"x#{j}", ir::Type.new(a.shape, a.dtype)] }
    ir::Builder.function(:composition, **params) { |b, *values| composition.call(b, *values) }
  end

  %i[cpu ruby mlx].each do |backend|
    cases.each_with_index do |(label, inputs, composition, eager, wrt), i|
      it "#{label} matches the eager engine on #{backend}" do
        skip_unless_backend(backend)
        bk = Maurograd::Backends.fetch(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f32, (100 * i) + j) }
        f = build.call(composition, arrays)
        cotangents = f.returns.each_with_index.map { |v, k| ir_input(v.shape, :normal, :f32, (100 * i) + 50 + k) }
        outs = ir::Interpreter.run(f, arrays.map { |a| bk.from(a) }, backend: backend)
        grads = ir::Interpreter.run(ir.vjp(f), (arrays + cotangents).map { |a| bk.from(a) }, backend: backend)

        wrt ||= arrays.each_index.select { |j| f.params[j].type.float? }
        tensors = arrays.each_with_index.map { |a, j| Maurograd::Tensor.new(a, requires_grad: wrt.include?(j), backend: backend) }
        results = Array(eager.call(*tensors))
        expect(results.size).to be == outs.size
        results.zip(outs).each { |t, o| expect(rel_err(o, t.data)).to be <= 1e-5 }

        loss = results.zip(cotangents).map { |t, ct| (t * Maurograd::Tensor.new(ct, backend: backend)).sum }.reduce(:+)
        loss.backward
        wrt.each { |j| expect(rel_err(grads[j], tensors[j].grad)).to be <= 1e-4 }
      end
    end
  end

  cases.each_with_index do |(label, inputs, composition), i|
    inputs = inputs.map { |shape, kind| [shape, (kind == :rows) ? :unit : kind] }
    it "#{label} has the gradients of finite differences" do
      arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f64, (100 * i) + j) }
      ir_gradcheck(build.call(composition, arrays), arrays)
    end
  end

  # At the kinks of the functions they are built from (max, |x|), the
  # compositions still have the right gradients: those of the smooth
  # functions, and PyTorch's at clamp's bounds.
  with "gradients at kinks" do
    def eager_grad(values)
      x = Maurograd::Tensor.new(Maurograd::CPU.array(values, :f64), requires_grad: true)
      yield(x).sum.backward
      x.backend.to_host(x.grad).to_a
    end

    it "is sigmoid(x) for softplus, and sigmoid(-x) for log_sigmoid, at 0" do
      expect(eager_grad([0.0, 0.0]) { |x| x.softplus }).to be == [0.5, 0.5]
      expect(eager_grad([0.0]) { |x| x.log_sigmoid }).to be == [0.5]
    end

    it "is sigmoid(z) - y for bce_with_logits at z = 0" do
      t = Maurograd::Tensor.new(Maurograd::CPU.array([1.0, 0.0], :f64))
      e = Maurograd::Eager.emitter(Maurograd.backend)
      expect(eager_grad([0.0, 0.0]) { |z| c.bce_with_logits(e, z, t, reduction: :sum) }).to be == [-0.5, 0.5]
    end

    it "passes clamp's gradient at the bounds themselves" do
      expect(eager_grad([-1.0, 1.0, 2.0]) { |x| x.clamp(min: -1, max: 1) }).to be == [1.0, 1.0, 0.0]
      expect(eager_grad([0.0]) { |x| x.clamp(min: 0) }).to be == [1.0]
    end

    it "is 0 for relu at 0" do
      expect(eager_grad([0.0]) { |x| x.relu }).to be == [0.0]
    end
  end

  it "gives batchnorm2d's running statistics from a batch: the mean and the unbiased variance" do
    x = ir_input([4, 3, 2, 2], :normal, :f32, 1)
    f = build.call(->(b, v) { c.batchnorm2d_statistics(b, v) }, [x])
    mean, var = run_function(f, [x])
    by_channel = host_values(x).each_slice(4).group_by.with_index { |_, k| k % 3 }.values.map(&:flatten)
    means = by_channel.map { |v| v.sum / 16 }
    want_mean = host_array(means, [3], :f64)
    want_var = host_array(by_channel.zip(means).map { |v, m| v.sum { |e| (e - m)**2 } / 15 }, [3], :f64)
    expect(rel_err(mean, want_mean)).to be <= 1e-5
    expect(rel_err(var, want_var)).to be <= 1e-5

    bn = Maurograd::Layers::BatchNorm2D.new(3, momentum: 1.0)
    bn.call(Maurograd::Tensor.new(x))
    expect(rel_err(bn.running_mean, want_mean)).to be <= 1e-5
    expect(rel_err(bn.running_var, want_var)).to be <= 1e-5
  end

  with "dropout" do
    let(:x) { ir_input([100, 100], :positive, :f32, 1) }

    it "zeroes about p of the elements, and scales the others by 1 / (1 - p)" do
      f = build.call(->(b, v) { c.dropout(b, v, p: 0.3) }, [x])
      y, = run_function(f, [x])
      pairs = host_values(y).zip(host_values(x)).reject { |out, _| out == 0 }
      expect((1 - (pairs.size / x.size.to_f) - 0.3).abs).to be < 0.03
      expect(pairs.map { |out, v| ((out - (v / 0.7)) / out).abs }.max).to be <= 1e-6
    end

    it "passes gradients through the kept elements only" do
      f = build.call(->(b, v) { c.dropout(b, v, p: 0.5) }, [x])
      dx, = run_function(ir.vjp(f), [x, Maurograd::CPU.full([100, 100], 1.0, :f32)])
      values = host_values(dx)
      expect(values.all? { |v| v == 0 || v == 2 }).to be == true
      expect((values.count(0) / x.size.to_f - 0.5).abs).to be < 0.03
    end

    it "is the identity when not training or with p 0, and zeroes everything with p 1" do
      b = ir::Builder.new
      v = b.param(ir.f32(2))
      expect(c.dropout(b, v, p: 0.5, training: false)).to be(:equal?, v)
      expect(c.dropout(b, v, p: 0)).to be(:equal?, v)
      f = build.call(->(bld, w) { c.dropout(bld, w, p: 1) }, [host_array([1, 2], [2])])
      expect(run_function(f, [host_array([1, 2], [2])]).first.to_a).to be == [0.0, 0.0]
    end
  end

  it "rejects what today's methods reject, with their messages" do
    b = ir::Builder.new
    x = b.param(ir.f32(2, 3))
    rejects = lambda do |message, &block|
      expect(&block).to raise_exception(ArgumentError, message: be == message)
    end
    rejects.call("clamp needs a min:, a max:, or both") { c.clamp(b, x) }
    rejects.call("clamp needs min <= max, got 2 and 1") { c.clamp(b, x, min: 2, max: 1) }
    rejects.call("chunk needs a positive number of parts, got 0") { c.chunk(b, x, 0) }
    rejects.call("upsample2d expects an NCHW tensor, got [2, 3]") { c.upsample2d(b, x) }
    rejects.call("dropout probability must be in [0, 1], got 1.5") { c.dropout(b, x, p: 1.5) }
    rejects.call("Linear: input last dim 3 must match weight In 2") { c.linear(b, x, b.param(ir.f32(4, 2))) }
    rejects.call("MSE expects pred and target of the same shape, got [2, 3] and [3]") { c.mse(b, x, b.param(ir.f32(3))) }
    rejects.call("reduction must be one of [:mean, :sum], got :max") { c.bce_with_logits(b, x, x, reduction: :max) }
    rejects.call("Target [N] must match logits N=2, got [3]") { c.cross_entropy_with_logits(b, x, b.param(ir.i32(3))) }
  end
end
