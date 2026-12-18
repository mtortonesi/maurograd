require "ir_gradcheck"
require "gradcheck"

# Maurograd.grad: gradients as Tensors without touching .grad, and with
# create_graph: true differentiable gradients. Every gradient rule's
# second derivatives against IR.vjp of IR.vjp, a gradient penalty and a
# Hessian-vector product against finite differences, then the API.
describe "Maurograd.grad" do
  include IRGradCheck
  include GradCheck

  ir = Maurograd::IR

  def tensor(values, grad: true, backend: :cpu) = Maurograd::Tensor.new(Maurograd::CPU.array(values, :f64), requires_grad: grad, backend: backend)

  with "second derivatives of every gradient rule against IR.vjp of IR.vjp" do
    IRGradCheck.cases.each_with_index do |(name, inputs, attrs, dtype), i|
      [[:cpu, dtype || :f64], [:mlx, :f32]].each do |backend, dt|
        next if backend == :mlx && attrs[:dtype] == :f64

        it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend} (#{dt})".squeeze(" ") do
          skip_unless_backend(backend)
          bk = Maurograd::Backends.fetch(backend)
          arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
          f = ir_function(name, arrays, attrs)
          cts = f.returns.each_with_index.map { |v, k| ir_input(v.shape, :normal, v.dtype, (100 * i) + 50 + k) }
          df = ir.vjp(f)
          ws = df.returns.each_with_index.map { |v, k| ir_input(v.shape, :normal, v.dtype, (100 * i) + 70 + k) }
          native = ->(list) { list.map { |a| bk.from(a) } }

          want = begin
            Maurograd::IR::Interpreter.run(ir.vjp(df), native.call(arrays + cts + ws), backend: backend)
          rescue NotImplementedError => e
            e
          end

          float = ->(t) { t.type.float? }
          xs = arrays.map { |a| Maurograd::Tensor.new(a, requires_grad: a.dtype != :i32, backend: backend) }
          ct_tensors = cts.map { |a| Maurograd::Tensor.new(a, requires_grad: true, backend: backend) }
          second = lambda do
            e = Maurograd::Eager.emitter(backend)
            results = Array(e.emit(name, *xs, **attrs))
            wrt = xs.select(&float)
            first = Maurograd.grad(results, wrt, grad_outputs: ct_tensors, create_graph: true, allow_unused: true)
            terms = first.each_with_index.filter_map do |g, k|
              g && e.reduce_sum(e.mul(g, Maurograd::Tensor.new(ws[xs.index(wrt[k])], backend: backend)))
            end
            Maurograd.grad(terms.reduce { |a, b| e.add(a, b) }, wrt + ct_tensors, allow_unused: true)
          end

          if want.is_a?(NotImplementedError)
            expect { second.call }.to raise_exception(NotImplementedError)
            next
          end
          got = second.call
          wrt_indices = xs.each_index.select { |j| float.call(xs[j]) } + (0...cts.size).map { |k| arrays.size + k }
          tolerance = (dt == :f64) ? 1e-10 : 1e-4
          wrt_indices.zip(got).each do |j, g|
            expected = bk.to_host(want[j])
            actual = g ? g.to_host : Maurograd::CPU.zeros(expected.shape, expected.dtype)
            expect(rel_err(actual, expected)).to be <= tolerance
          end
        end
      end
    end
  end

  with "against finite differences" do
    # A critic D(x) = w2 . tanh(W1 x + b1), its WGAN-GP gradient penalty
    # mean((|dD/dx| - 1)^2) over a batch, and the penalty's gradient with
    # respect to the parameters (through the gradient: second order).
    it "differentiates a gradient penalty" do
      x = Maurograd::Tensor.new(ir_input([4, 3], :normal, :f64, 1))
      gradcheck([[5, 3], [5], [1, 5]]) do |w1, b1, w2|
        # (gradcheck computes its finite differences under no_grad.)
        dx = Maurograd.enable_grad do
          xr = Maurograd::Tensor.new(x.data, requires_grad: true)
          Maurograd.grad(xr.linear(w1, b1).tanh.linear(w2).sum, xr, create_graph: true)
        end
        norms = ((dx * dx).sum(axis: 1) + 1e-12)**0.5
        ((norms - 1.0)**2).mean
      end
    end

    it "gives Hessian-vector products" do
      v = ir_input([2, 4], :normal, :f64, 2)
      gradcheck([[2, 4]]) do |z|
        # H v = d/dz <g(z), v>; checking its gradient checks third
        # derivatives.
        Maurograd.enable_grad do
          g = Maurograd.grad((z.log_softmax.exp * z).sum, z, create_graph: true)
          Maurograd.grad((g * Maurograd::Tensor.new(v)).sum, z, create_graph: true)
        end
      end
    end
  end

  with "the API" do
    it "gives x^3's derivatives, leaving .grad alone" do
      x = tensor([1.0, 2.0])
      dx = Maurograd.grad((x * x * x).sum, x, create_graph: true)
      expect(dx.to_host.to_a).to be == [3.0, 12.0]
      expect(dx.requires_grad).to be == true
      expect(Maurograd.grad(dx.sum, x).data.to_a).to be == [6.0, 12.0]
      expect(x.grad).to be_nil
    end

    it "gives gradients that require no grad without create_graph, and keeps the graph" do
      x = tensor([1.0, 2.0])
      y = (x * x).sum
      dx = Maurograd.grad(y, x)
      expect(dx.requires_grad).to be == false
      expect(dx.creator).to be_nil
      expect(Maurograd.grad(y, x).data.to_a).to be == [2.0, 4.0]
      y.backward
      expect(x.backend.to_host(x.grad).to_a).to be == [2.0, 4.0]
    end

    it "takes Arrays of outputs and inputs, and grad_outputs" do
      x = tensor([1.0, 2.0])
      w = tensor([3.0])
      y1 = x * w
      y2 = (x * x).sum
      dx, dw = Maurograd.grad([y1, y2], [x, w], grad_outputs: [Maurograd::CPU.array([1.0, -1.0], :f64), nil])
      expect(dx.to_host.to_a).to be == [3.0 + 2.0, -3.0 + 4.0]
      expect(dw.to_host.to_a).to be == [1.0 - 2.0]
    end

    it "differentiates through a Tensor given as grad_output" do
      x = tensor([1.0, 2.0])
      v = tensor([0.5, 2.0])
      g = Maurograd.grad(x * x, x, grad_outputs: v, create_graph: true)   # 2 x v
      dv = Maurograd.grad(g.sum, v)
      expect(dv.to_host.to_a).to be == [2.0, 4.0]
    end

    it "differentiates with respect to intermediate tensors, and an output itself" do
      x = tensor([1.0, 2.0])
      h = x * 3.0
      y = (h * h).sum
      dh, dy = Maurograd.grad(y, [h, y])
      expect(dh.to_host.to_a).to be == [6.0, 12.0]
      expect(dy.item).to be == 1.0
    end

    it "adds up the gradients of a tensor's several uses" do
      x = tensor([1.0, 2.0, 3.0, 4.0])
      a, b = x.chunk(2)
      dx = Maurograd.grad((a * b).sum + b.sum, x)
      expect(dx.to_host.to_a).to be == [3.0, 4.0, 2.0, 3.0]
    end

    it "records under create_graph even inside no_grad, and restores it" do
      x = tensor([2.0])
      y = (x * x * x).sum
      dx = Maurograd.no_grad { Maurograd.grad(y, x, create_graph: true) }
      expect(dx.requires_grad).to be == true
      expect(Maurograd.grad_enabled?).to be == true
      Maurograd.no_grad do
        Maurograd.grad(y, x, create_graph: true)
        expect(Maurograd.grad_enabled?).to be == false
      end
    end

    it "gives nil for unused inputs with allow_unused, and raises otherwise" do
      x = tensor([1.0])
      u = tensor([2.0])
      y = (x * 2.0).sum
      expect(Maurograd.grad(y, [x, u], allow_unused: true).last).to be_nil
      expect { Maurograd.grad(y, [x, u]) }.to raise_exception(ArgumentError, message: be == "input 1 was not used to compute the outputs (see allow_unused:)")
    end

    it "rejects what it can't differentiate" do
      x = tensor([1.0, 2.0])
      c = tensor([1.0], grad: false)
      y = x * 2.0
      expect { Maurograd.grad(y.sum, c) }.to raise_exception(ArgumentError, message: be == "input 0 does not require grad")
      expect { Maurograd.grad(c.sum, x) }.to raise_exception(ArgumentError, message: be == "output 0 does not require grad")
      expect { Maurograd.grad(y, x) }.to raise_exception(RuntimeError, message: be(:include?, "only for scalar"))
      expect { Maurograd.grad([y], x, grad_outputs: [nil, nil]) }.to raise_exception(ArgumentError, message: be == "2 grad_outputs for 1 outputs")
      expect { Maurograd.grad(y, x, grad_outputs: Maurograd::Tensor.new([1.0, 1.0], backend: :cpu)) }
        .to raise_exception(ArgumentError, message: be(:start_with?, "the gradient is a f32[2] on cpu, the output a f64[2]"))
      expect { Maurograd.grad(y, [x, 1.0]) }.to raise_exception(ArgumentError, message: be(:start_with?, "inputs must be Tensors"))
    end

    it "raises for second derivatives through max pooling" do
      x = Maurograd::Tensor.new(ir_input([1, 1, 4, 4], :normal, :f32, 3), requires_grad: true)
      dx = Maurograd.grad(x.maxpool2d(2).sum, x, create_graph: true)
      expect { Maurograd.grad((dx * dx).sum, x) }.to raise_exception(NotImplementedError, message: be == "maxpool2d_grad has no gradient rule")
    end

    it "runs on MLX" do
      skip_unless_backend(:mlx)
      x = Maurograd::Tensor.new([1.0, 2.0], requires_grad: true, backend: :mlx)
      dx = Maurograd.grad((x * x * x).sum, x, create_graph: true)
      expect(dx.backend).to be(:equal?, Maurograd::Backends.fetch(:mlx))
      expect(Maurograd.grad(dx.sum, x).to_host.to_a).to be == [6.0, 12.0]
    end
  end
end
