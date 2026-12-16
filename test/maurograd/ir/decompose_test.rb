describe "IR decompositions" do
  let(:ir) { Maurograd::IR }

  # A registry with a core op, `double`, and an extension op on top of it,
  # `quadruple`; then `octuple` on top of `quadruple`.
  let(:registry) do
    Maurograd::IR::Registry.new.tap do |r|
      r.define(:double) do
        operands :x
        infer { |x| x }
      end
      r.define(:quadruple) do
        operands :x
        traits :extension
        infer { |x| x }
        decompose { |b, x| b.double(b.double(x)) }
      end
      r.define(:octuple) do
        operands :x
        traits :extension
        infer { |x| x }
        decompose { |b, x| b.double(b.quadruple(x)) }
      end
    end
  end

  # A backend whose kernels are `double`, and maybe `quadruple`.
  def toy_backend(quadruple: nil, calls: [])
    kernels = Module.new
    kernels.define_singleton_method(:double) do |x|
      calls << :double
      x * 2
    end
    if quadruple
      kernels.define_singleton_method(:quadruple) do |x|
        calls << :quadruple
        quadruple.call(x)
      end
    end
    Module.new do
      define_singleton_method(:ir_kernels) { kernels }
      def self.backend_name = :toy

      def self.native?(x) = x.is_a?(Numo::NArray)

      def self.ir_dtype(x) = Maurograd::Backends::CPU.ir_dtype(x)
    end
  end

  def octuple_function
    ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.octuple(x) }
  end

  it "replaces extension ops with core ops, recursively" do
    f = ir.decompose(octuple_function)
    expect(f.to_s).to be == <<~IR
      func @f(%0: f32[2]) -> f32[2] {
        %1 = double %0 : f32[2]
        %2 = double %1 : f32[2]
        %3 = double %2 : f32[2]
        return %3
      }
    IR
  end

  it "decomposes only the ops the predicate selects" do
    f = ir.decompose(octuple_function) { |op| op.name == :octuple }
    expect(f.body.map(&:name)).to be == %i[quadruple double]
  end

  it "keeps several results and the returned values" do
    x = ir::Builder.function(:f, x: ir.f32(2, 4, 3, 3), gamma: ir.f32(4)) do |b, xx, gamma|
      dx, dgamma, dbeta = b.batchnorm2d_grad(xx, xx, gamma)
      [dbeta, dx, dgamma, xx]
    end
    d = ir.decompose(x)
    expect(d.returns.map(&:type)).to be == [ir.f32(4), ir.f32(2, 4, 3, 3), ir.f32(4), ir.f32(2, 4, 3, 3)]
    expect(d.returns.last).to be == d.params.first
    expect(d.body.none? { |o| o.op.trait?(:extension) }).to be == true
  end

  it "rejects a decomposition that gives the wrong types" do
    registry.define(:broken) do
      operands :x
      traits :extension
      infer { |x| x }
      decompose { |b, x| [x, x] }
    end
    expect do
      ir.decompose(ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.broken(x) })
    end.to raise_exception(ir::Error, message: be == "the decomposition of broken gives f32[2], f32[2], but broken gives f32[2]")
  end

  it "requires a decomposition of every extension op" do
    expect do
      registry.define(:incomplete) do
        traits :extension
        infer { ir.f32 }
      end
    end.to raise_exception(ArgumentError, message: be == "incomplete: an extension op needs a decomposition")
  end

  describe "in the interpreter" do
    it "runs the decomposition of an op the backend has no kernel for, recursively" do
      calls = []
      out, = ir::Interpreter.run(octuple_function, [Numo::SFloat[1, 2]], backend: toy_backend(calls: calls))
      expect(out).to be == Numo::SFloat[8, 16]
      expect(calls).to be == %i[double double double]
    end

    it "prefers a kernel to the decomposition" do
      calls = []
      backend = toy_backend(quadruple: ->(x) { x * 4 }, calls: calls)
      out, = ir::Interpreter.run(octuple_function, [Numo::SFloat[1, 2]], backend: backend)
      expect(out).to be == Numo::SFloat[8, 16]
      expect(calls).to be == %i[quadruple double]
    end

    it "falls back to the decomposition when a kernel raises NotImplementedError" do
      calls = []
      backend = toy_backend(quadruple: ->(_x) { raise NotImplementedError, "not today" }, calls: calls)
      out, = ir::Interpreter.run(octuple_function, [Numo::SFloat[1, 2]], backend: backend)
      expect(out).to be == Numo::SFloat[8, 16]
      expect(calls).to be == %i[quadruple double double double]
    end

    it "builds each decomposition once" do
      backend = toy_backend
      f = octuple_function
      decompositions = Maurograd::IR::Interpreter.instance_variable_get(:@decompositions) || {}
      before = decompositions.size
      3.times { ir::Interpreter.run(f, [Numo::SFloat[1, 2]], backend: backend) }
      after = Maurograd::IR::Interpreter.instance_variable_get(:@decompositions).size
      expect(after - before).to be == 1 # octuple, with quadruple expanded inside it
    end

    it "runs f64 normalizations on the CPU through their decomposition" do
      x = Numo::DFloat.new(2, 3, 2, 2).rand_norm
      gamma = Numo::DFloat.new(3).rand_norm
      beta = Numo::DFloat.new(3).rand_norm
      f = ir::Builder.function(:f, x: ir.f64(2, 3, 2, 2), gamma: ir.f64(3), beta: ir.f64(3)) { |b, *xs| b.batchnorm2d(*xs) }
      y, = ir::Interpreter.run(f, [x, gamma, beta], backend: :cpu)
      expect(y).to be_a(Numo::DFloat)
      mean = x.mean(axis: [0, 2, 3], keepdims: true)
      var = ((x - mean)**2).mean(axis: [0, 2, 3], keepdims: true)
      want = ((x - mean) / Numo::NMath.sqrt(var + 1e-5) * gamma.reshape(1, 3, 1, 1)) + beta.reshape(1, 3, 1, 1)
      expect((y - want).abs.max).to be < 1e-12
    end

    it "still reports an op with neither a kernel nor a decomposition" do
      f = ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.double(x) }
      backend = Module.new do
        def self.ir_kernels = Module.new
        def self.backend_name = :empty

        def self.native?(x) = true

        def self.ir_dtype(x) = :f32
      end
      expect { ir::Interpreter.run(f, [Numo::SFloat[1, 2]], backend: backend) }.to raise_exception(
        NotImplementedError, message: be == "backend empty has no kernel for double"
      )
    end
  end
end
