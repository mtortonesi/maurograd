require "ir_gradcheck"
require "gradcheck"

# Backward through the eager emitter's Autograd::Nodes: every gradient
# rule's test case (IRGradCheck.cases) run on Tensors, against IR.vjp
# through the interpreter on the same backend; then the recording rules,
# graphs mixing old ops and nodes, and the walk.
describe "Eager autograd" do
  include IRGradCheck
  include GradCheck

  # The eager gradients of an op's operands, for random cotangents of its
  # results, and IR.vjp's, both as host arrays.
  def eager_and_ir_grads(backend, name, arrays, attrs, seed)
    bk = Maurograd::Backends.fetch(backend)
    e = Maurograd::Eager.emitter(backend)
    f = ir_function(name, arrays, attrs)
    cotangents = f.returns.each_with_index.map { |value, k| ir_input(value.shape, :normal, value.dtype, seed + k) }
    want = Maurograd::IR::Interpreter.run(Maurograd::IR.vjp(f), (arrays + cotangents).map { |a| bk.from(a) }, backend: backend)

    tensors = arrays.map { |a| Maurograd::Tensor.new(a, requires_grad: true, backend: backend) }
    results = Array(e.emit(name, *tensors, **attrs))
    if results.size == 1
      results.first.backward(bk.from(cotangents.first))
    else
      # Several results: the loss sum_k <cotangent_k, result_k>.
      results.zip(cotangents).map { |r, ct| e.reduce_sum(e.mul(r, Maurograd::Tensor.new(ct, backend: backend))) }.reduce { |a, b| e.add(a, b) }.backward
    end
    # No gradient reached (a rule gave none): IR.vjp's zeros.
    [tensors.map { |t| bk.to_host(t.grad || bk.zeros(t.shape)) }, want.map { |g| bk.to_host(g) }]
  end

  with "every gradient rule against IR.vjp" do
    IRGradCheck.cases.each_with_index do |(name, inputs, attrs, dtype), i|
      dtype ||= :f64
      [[:cpu, dtype], [:mlx, :f32]].each do |backend, dt|
        # MLX has no f64.
        next if backend == :mlx && attrs[:dtype] == :f64

        it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend} (#{dt})".squeeze(" ") do
          skip_unless_backend(backend)
          arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
          got, want = eager_and_ir_grads(backend, name, arrays, attrs, (100 * i) + 50)
          got.zip(want).each { |g, w| expect(rel_err(g, w)).to be <= ((dt == :f64) ? 1e-12 : 1e-5) }
        end
      end
    end
  end

  with "recording" do
    let(:e) { Maurograd::Eager.emitter(Maurograd.backend) }
    let(:x) { Maurograd::Tensor.new([[1.0, -2.0], [3.0, 0.5]], requires_grad: true) }
    let(:c) { Maurograd::Tensor.new([[2.0, 1.0], [0.5, -1.0]]) }

    it "records a node when an operand requires grad" do
      y = e.mul(x, c)
      expect(y.requires_grad).to be == true
      expect(y.creator).to be_a(Maurograd::Autograd::Node)
      expect(y.creator.op.name).to be == :mul
      expect(y.creator.inputs[0]).to be(:equal?, x)
      expect(y.creator.inputs[1]).to be(:equal?, c)
      expect(y.creator.inspect).to be == "#<Maurograd::Autograd::Node mul>"
    end

    it "records nothing when no operand requires grad, under no_grad, or for non-differentiable ops" do
      [e.mul(c, c), Maurograd.no_grad { e.mul(x, c) }, e.greater(x, c)].each do |y|
        expect(y.requires_grad).to be == false
        expect(y.creator).to be_nil
      end
    end

    it "keeps the results only for rules that use them" do
      expect(e.mul(x, c).creator.outputs).to be_nil
      y = e.div(x, c)
      expect(y.creator.outputs).to be == [y]
    end

    it "records the decomposition of an op with no rule of its own" do
      g = Maurograd::Tensor.new(Numo::SFloat.new(2, 3, 2, 2).rand_norm, requires_grad: true)
      xb = Maurograd::Tensor.new(Numo::SFloat.new(2, 3, 2, 2).rand_norm)
      gamma = Maurograd::Tensor.new(Numo::SFloat[1, 2, 3])
      dx, = e.batchnorm2d_grad(g, xb, gamma)
      expect(dx.requires_grad).to be == true
      expect(dx.creator.op.name).not.to be == :batchnorm2d_grad
    end

    it "makes Ruby numbers constants of the tensor's dtype" do
      y = (2.0 - x) * 3
      y.sum.backward
      expect(numo(x.grad)).to be == Numo::SFloat.new(2, 2).fill(-3)
    end
  end

  with "backward" do
    let(:e) { Maurograd::Eager.emitter(Maurograd.backend) }

    it "matches finite differences through nodes and old ops mixed" do
      gradcheck([[2, 3], [3, 4], [4]]) do |a, w, bias|
        h = e.tanh(e.add(a.matmul(w), bias))        # old MatMul, then nodes
        (e.mul(h, h) + e.exp(h)).log_softmax         # a node, old Add, old LogSoftmax
      end
    end

    it "matches finite differences where values are used several times" do
      gradcheck([[3, 4]]) do |a|
        s = e.logistic(a)
        e.add(e.mul(s, a), e.div(a, e.add(s, s)))
      end
    end

    it "matches finite differences of compositions" do
      ir = Maurograd::IR::Compositions
      gradcheck([[3, 5], [4, 5], [4]]) { |a, w, bias| ir.softplus(e, ir.linear(e, a, w, bias)) }
      target = Maurograd::Tensor.new(Numo::DFloat[[0.2, 0.3, 0.5, 0.0]] * Numo::DFloat.ones(3, 1))
      gradcheck([[3, 4]]) { |logits| ir.cross_entropy_with_logits(e, logits, target) }
    end

    it "gives no gradient to operands that don't need one, without computing it" do
      calls = []
      kernels = Maurograd::Backends::CPU::Kernels.clone
      matmul = kernels.method(:matmul)
      kernels.define_singleton_method(:matmul) do |a, b, *flags|
        calls << :matmul
        matmul.call(a, b, *flags)
      end
      backend = Maurograd::Backends::CPU.dup
      backend.define_singleton_method(:ir_kernels) { kernels }
      em = Maurograd::Eager::Emitter.new(backend)
      a = Maurograd::Tensor.wrap(cpu(Numo::SFloat[[1, 2], [3, 4]]), backend)
      w = Maurograd::Tensor.new(Numo::SFloat[[1], [-1]], requires_grad: true, backend: backend)
      em.reduce_sum(em.matmul(a, w)).backward
      expect(numo(w.grad)).to be == Numo::SFloat[[4], [6]]
      expect(a.grad).to be_nil
      expect(calls).to be == [:matmul, :matmul]
    end

    it "gives no gradient through integers" do
      x = Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true)
      i = Maurograd::Tensor.new(Numo::Int32[3, 4])
      e.reduce_sum(e.mul(x, e.cast(i, dtype: :f32))).backward
      expect(numo(x.grad)).to be == Numo::SFloat[3, 4]
    end

    it "starts from a gradient of the tensor's dtype, and checks its shape" do
      x = Maurograd::Tensor.new(Numo::DFloat[1, 2], requires_grad: true)
      e.reduce_sum(e.mul(x, x)).backward
      expect(numo(x.grad)).to be == Numo::DFloat[2, 4]
      x.grad = nil
      e.mul(x, x).backward(Numo::SFloat[1, 1])
      expect(numo(x.grad)).to be == Numo::DFloat[2, 4]
      expect { e.mul(x, x).backward(Numo::DFloat[1, 1, 1]) }
        .to raise_exception(ArgumentError, message: be == "the gradient has shape [3], the tensor [2]")
    end

    it "accumulates into .grad over several backward passes" do
      x = Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true)
      2.times { e.reduce_sum(e.mul(x, x)).backward }
      expect(numo(x.grad)).to be == Numo::SFloat[4, 8]
    end

    it "runs the rules with recording off" do
      x = Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true)
      y = e.exp(x)
      e.reduce_sum(y).backward
      expect(Maurograd::Backends.fetch(Maurograd.backend).native?(y.grad)).to be == true
      expect(Maurograd.grad_enabled?).to be == true
    end

    it "walks long chains without exhausting the stack" do
      x = Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true)
      y = x
      20_000.times { y = e.neg(y) }
      e.reduce_sum(y).backward
      expect(numo(x.grad)).to be == Numo::SFloat[1, 1]
    end

    it "raises for a differentiable op with no gradient rule, on the gradient's path" do
      g = Maurograd::Tensor.new(Numo::SFloat.new(1, 1, 1, 1).fill(1), requires_grad: true)
      x = Maurograd::Tensor.new(Numo::SFloat.new(1, 1, 2, 2).seq)
      y = e.maxpool2d_grad(g, x, kernel: [2, 2], stride: 2)
      expect { e.reduce_sum(y).backward }.to raise_exception(NotImplementedError, message: be == "maxpool2d_grad has no gradient rule")
    end
  end

  with "a toy registry" do
    # The IR's ops, plus `twins` (x -> [2x, x], two results) and
    # `broken` (a rule giving the wrong type), with CPU kernels.
    let(:registry) do
      Maurograd::IR::Registry.new.tap do |r|
        Maurograd::IR.registry.each { |op| r.register(op) }
        r.define(:twins) do
          operands :x
          infer { |x| [x, x] }
          vjp { |b, (g1, g2), _x| [b.add(b.add(g1, g1), g2)] }
        end
        r.define(:broken) do
          operands :x
          infer { |x| x }
          vjp { |b, g, _x| [b.reduce_sum(g)] }
        end
      end
    end

    let(:backend) do
      kernels = Maurograd::Backends::CPU::Kernels.clone
      kernels.define_singleton_method(:twins) { |x| [x * 2, x] }
      kernels.define_singleton_method(:broken) { |x| x }
      Maurograd::Backends::CPU.dup.tap { |bk| bk.define_singleton_method(:ir_kernels) { kernels } }
    end

    let(:e) { Maurograd::Eager::Emitter.new(backend, registry: registry) }
    let(:x) { Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true, backend: backend) }

    it "runs a multi-result op's rule once, with every result's gradient" do
      a, b = e.twins(x)
      expect(a.creator).to be(:equal?, b.creator)
      expect(a.creator.outputs).to be == [a, b]
      e.reduce_sum(e.add(e.mul(a, a), b)).backward
      expect(numo(x.grad)).to be == Numo::SFloat[9, 17]   # d(4x^2 + x)/dx = 8x + 1
    end

    it "gives zeros to the results no gradient reached" do
      _, b = e.twins(x)
      e.reduce_sum(b).backward
      expect(numo(x.grad)).to be == Numo::SFloat[1, 1]
    end

    it "gives Maurograd.grad zeros for the results no gradient reached" do
      _, b = e.twins(x)
      expect(numo(Maurograd.grad(e.reduce_sum(b), x).data)).to be == Numo::SFloat[1, 1]
      a, b = e.twins(x)
      expect(numo(Maurograd.grad([e.reduce_sum(a), e.reduce_sum(b)], x).data)).to be == Numo::SFloat[3, 3]
    end

    it "checks the gradients a rule gives" do
      expect { e.reduce_sum(e.broken(x)).backward }
        .to raise_exception(Maurograd::IR::Error, message: be == "the gradient rule of broken gives f32[], for operands f32[2]")
    end
  end
end
