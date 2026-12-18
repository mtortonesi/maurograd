require "ir_kernel_check"

# The eager emitter against the IR interpreter: every op, run on Tensors as
# it is emitted, gives what the interpreter gives for a one-op function, on
# CPU and Ruby (f32, f64) and MLX (f32): kernels, and decompositions where a
# backend has no kernel (the Ruby backend's normalizations, for one).
describe Maurograd::Eager do
  include IRKernelCheck

  ir = Maurograd::IR
  configs = {"cpu f32" => [:cpu, :f32], "cpu f64" => [:cpu, :f64], "ruby f32" => [:ruby, :f32], "ruby f64" => [:ruby, :f64], "mlx f32" => [:mlx, :f32]}
  normal = ->(*shapes) { shapes.map { |s| [s, :normal] } }

  # [op, [[shape, kind], ...], attrs, f32_only]
  cases = [
    *%i[neg abs exp tanh logistic].map { |name| [name, normal.call([2, 3]), {}] },
    *%i[log log1p sqrt].map { |name| [name, [[[2, 3], :positive]], {}] },
    [:neg, [[[2, 3], [:indices, 5]]], {}],
    [:pow, [[[2, 3], :positive]], {exponent: -1.5}],
    *%i[add sub mul maximum minimum greater greater_equal].map { |name| [name, normal.call([2, 3], [3]), {}] },
    [:div, [[[2, 3], :normal], [[2, 1], :away]], {}],
    [:reduce_sum, normal.call([2, 3, 4]), {axes: [0, 2], keepdims: true}],
    [:reduce_max, normal.call([2, 3, 4]), {}],
    [:reshape, normal.call([2, 3, 4]), {shape: [4, 6]}],
    [:transpose, normal.call([2, 3, 4]), {perm: [2, 0, 1]}],
    [:broadcast_to, normal.call([3, 1]), {shape: [2, 3, 4]}],
    [:slice, normal.call([2, 5, 3]), {axis: 1, start: 1, stop: 4}],
    [:pad, normal.call([2, 3]), {axis: 0, before: 1, after: 2}],
    [:concat, normal.call([2, 1, 3], [2, 2, 3], [2, 1, 3]), {axis: 1}],
    [:matmul, normal.call([3, 4], [4, 2]), {}],
    [:matmul, normal.call([4, 3], [2, 4]), {transpose_a: true, transpose_b: true}],
    [:solve, [[[3, 3], :dominant], [[3, 2], :normal]], {}],
    [:inv, [[[3, 3], :dominant]], {}],
    [:logdet, [[[3, 3], :dominant]], {}],
    [:conv2d, normal.call([2, 3, 7, 7], [4, 3, 3, 3]), {stride: 2, padding: 1}, true],
    [:conv_transpose2d, normal.call([2, 4, 4, 4], [4, 3, 3, 3]), {stride: 2, padding: 1, output_padding: [1, 0]}, true],
    [:conv2d_weight_grad, normal.call([2, 3, 7, 7], [2, 4, 4, 4]), {kernel: [3, 3], stride: 2, padding: 1}, true],
    [:maxpool2d, normal.call([2, 3, 7, 7]), {kernel: [3, 3], stride: 2, padding: 1}, true],
    [:maxpool2d_grad, normal.call([2, 3, 4, 4], [2, 3, 7, 7]), {kernel: [3, 3], stride: 2, padding: 1}, true],
    [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4}],
    [:cast, normal.call([2, 3]), {dtype: :i32}],
    [:relu, normal.call([3, 4]), {}],
    [:relu_grad, normal.call([3, 4], [3, 4]), {}],
    [:tanh_grad, normal.call([3, 4], [3, 4]), {}],
    [:logistic_grad, normal.call([3, 4], [3, 4]), {}],
    [:logsumexp, normal.call([2, 3, 4]), {axes: 1}],
    [:log_softmax, normal.call([3, 4]), {}],
    [:batchnorm2d, normal.call([2, 3, 2, 3], [3], [3]), {eps: 1e-3}],
    [:batchnorm2d_grad, normal.call([2, 3, 2, 2], [2, 3, 2, 2], [3]), {}],
    [:group_norm, normal.call([2, 4, 3], [4], [4]), {groups: 2}],
    [:group_norm_grad, normal.call([2, 4, 3], [2, 4, 3], [4]), {groups: 2}]
  ]

  configs.each do |config, (backend, dtype)|
    cases.each_with_index do |(name, inputs, attrs, f32_only), i|
      next if f32_only && dtype != :f32

      it "runs #{name} #{inputs.map(&:first).inspect} as the interpreter does (#{config})" do
        skip_unless_backend(backend)
        bk = Maurograd::Backends.fetch(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dtype, (100 * i) + j) }
        want = run_ir_all(backend, name, arrays, attrs)
        got = Array(Maurograd::Eager.emitter(backend).emit(name, *arrays.map { |a| Maurograd::Tensor.new(a, backend: backend) }, **attrs))
        expect(got.map(&:type)).to be == ir_function(name, arrays, attrs).returns.map(&:type)
        expect(got.map(&:requires_grad)).to be == [false] * got.size
        got.zip(want).each { |t, w| expect(rel_err(bk.to_numo(t.data), w)).to be <= 1e-6 }
      end
    end

    it "makes constants and random arrays of the requested type (#{config})" do
      skip_unless_backend(backend)
      e = Maurograd::Eager.emitter(backend)
      expect(e.emit(:constant, value: 2, dtype: dtype).type).to be == ir::Type.new([], dtype)
      expect(e.random_normal(shape: [2, 3], dtype: dtype).type).to be == ir::Type.new([2, 3], dtype)
      expect(e.random_bernoulli(shape: [4], p: 0.5, dtype: dtype).type).to be == ir::Type.new([4], dtype)
    end
  end

  it "runs the compositions on Tensors" do
    e = Maurograd::Eager.emitter(Maurograd.backend)
    x = Maurograd::Tensor.new(ir_input([5, 4], :normal, :f32, 1))
    t = Maurograd::Tensor.new(ir_input([5], [:indices, 4], :f32, 2))
    want = Maurograd::Losses::CrossEntropyWithLogits.apply(x, t).data
    expect(rel_err(Maurograd::IR::Compositions.cross_entropy_with_logits(e, x, t).data, want)).to be <= 1e-6
    chunks = Maurograd::IR::Compositions.chunk(e, x, 3)
    expect(chunks.map(&:shape)).to be == [[2, 4], [2, 4], [1, 4]]
  end

  with "checks" do
    let(:e) { Maurograd::Eager.emitter(Maurograd.backend) }
    let(:x) { Maurograd::Tensor.new(Numo::SFloat[1, 2]) }

    it "rejects what the IR builder rejects, with its messages" do
      d = Maurograd::Tensor.new(Numo::DFloat[1, 2])
      expect { e.add(x, d) }.to raise_exception(ArgumentError, message: be == "add: operand dtypes differ: f32[2], f64[2]")
      expect { e.reduce_sum(x, axes: 3) }.to raise_exception(ArgumentError, message: be == "reduce_sum: attribute axes: axis 3 is out of range for rank 1")
      expect { e.add(x) }.to raise_exception(ArgumentError, message: be(:start_with?, "add: expects 2 operands"))
      expect { e.add(x, 1.0) }.to raise_exception(ArgumentError, message: be == "add: operands must be Tensors, got 1.0")
    end

    it "rejects tensors of another backend" do
      skip_unless_backend(:mlx)
      y = Maurograd::Tensor.new(Numo::SFloat[1, 2], backend: :mlx)
      expect { e.add(x, y) }.to raise_exception(ArgumentError, message: be(:start_with?, "tensors on different backends (#{Maurograd.backend.backend_name} and mlx)"))
    end

    it "takes its ops from the registry of with_registry, and only within it" do
      toy = Maurograd::IR::Registry.new.tap do |r|
        Maurograd::IR.registry.each { |op| r.register(op) unless op.name == :neg }
        r.define(:neg) do
          operands :x
          infer { |_x| raise ArgumentError, "the toy neg" }
        end
      end
      expect { e.with_registry(toy) { e.neg(x) } }.to raise_exception(ArgumentError, message: be == "neg: the toy neg")
      expect(numo(e.neg(x).data)).to be == Numo::SFloat[-1, -2]
      expect { Maurograd::Eager::Emitter.new(e.backend, registry: toy).neg(x) }.to raise_exception(ArgumentError, message: be == "neg: the toy neg")
    end

    it "keeps no signature for a call that fails, and none tied to the caller's Hash" do
      expect { e.reduce_sum(x, axes: 3) }.to raise_exception(ArgumentError)
      expect { e.reduce_sum(x, axes: 3) }.to raise_exception(ArgumentError)
      attrs = {axes: 0}
      expect(numo(e.reduce_sum(x, **attrs).data)).to be == Numo::SFloat.cast(3)
      attrs[:keepdims] = true
      expect(e.reduce_sum(x, axes: 0).shape).to be == []
      expect(e.reduce_sum(x, axes: 0, keepdims: true).shape).to be == [1]
    end

    it "checks kernel results against the inferred types" do
      cpu = Maurograd::Backends::CPU
      broken = Module.new do
        define_singleton_method(:neg) { |a| Maurograd::CPU.reshape(a, [a.size, 1]) }
      end
      # The CPU backend, with a kernel table whose neg gives the wrong shape.
      backend = cpu.dup
      backend.define_singleton_method(:backend_name) { :broken }
      backend.define_singleton_method(:ir_kernels) { broken }
      tensor = Maurograd::Tensor.wrap(cpu(Numo::SFloat[1, 2]), backend)
      expect { Maurograd::Eager::Emitter.new(backend).neg(tensor) }
        .to raise_exception(Maurograd::IR::Error, message: be == "kernel broken.neg should be f32[2], got f32 of shape [2, 1]")
    end
  end

  with "constants" do
    let(:e) { Maurograd::Eager.emitter(Maurograd.backend) }

    it "makes each (value, dtype) once, in a new Tensor each time" do
      a = e.constant(value: 0.5, dtype: :f32)
      b = e.constant(value: 0.5, dtype: :f32)
      expect(a).not.to be(:equal?, b)
      expect(a.data).to be(:equal?, b.data)
      expect(e.constant(value: 0.5, dtype: :f64).dtype).to be == :f64
      expect { e.constant(value: 0.5, dtype: :i32) }.to raise_exception(ArgumentError)
    end
  end
end

describe Maurograd::Tensor do
  let(:x) { Maurograd::Tensor.new(Numo::SFloat[[1, 2], [3, 4]]) }

  it "has an IR dtype and type, interned" do
    expect(x.dtype).to be == :f32
    expect(x.type).to be == Maurograd::IR.f32(2, 2)
    expect(x.type).to be(:equal?, Maurograd::Tensor.new(Numo::SFloat.zeros(2, 2)).type)
    expect(Maurograd::Tensor.new(Numo::Int32[1]).dtype).to be == :i32
    expect(Maurograd::Tensor.new(Numo::Int64[1]).dtype).to be == :i32
  end

  it "recomputes its type when its data changes" do
    expect(x.type.shape).to be == [2, 2]
    x.data = cpu(Numo::DFloat[1, 2, 3])
    expect(x.type).to be == Maurograd::IR.f64(3)
  end

  it "lets numbers come first in arithmetic" do
    expect(numo((2.0 - x).data)).to be == Numo::SFloat[[1, 0], [-1, -2]]
    expect(numo((0.5 * x).data)).to be == Numo::SFloat[[0.5, 1], [1.5, 2]]
    expect(Maurograd::Backends.fetch(Maurograd.backend).native?((2.0 - x).data)).to be == true
    expect { x.coerce("2") }.to raise_exception(TypeError, message: be == "String can't be coerced into Maurograd::Tensor")
  end
end
