describe Maurograd::IR::Interpreter do
  let(:ir) { Maurograd::IR }

  it "runs a function on the CPU, returning one array per returned value" do
    f = ir::Builder.function(:f, x: ir.f32(2, 3), y: ir.f32(3)) do |b, x, y|
      s = b.add(x, y)
      [b.reduce_sum(s, axes: 0), s, x]
    end
    x = cpu(Numo::SFloat[[1, 2, 3], [4, 5, 6]])
    y = cpu(Numo::SFloat[10, 20, 30])
    total, s, same_x = ir::Interpreter.run(f, [x, y], backend: :cpu)
    expect(numo(total)).to be == Numo::SFloat[25, 47, 69]
    expect(numo(s)).to be == Numo::SFloat[[11, 22, 33], [14, 25, 36]]
    expect(same_x).to be(:equal?, x)
  end

  it "runs on the default backend" do
    f = ir::Builder.function(:f, x: ir.f64(2)) { |b, x| b.neg(x) }
    expect(ir::Interpreter.run(f, [native(Numo::DFloat[1, -2])]).map { |a| numo(a) }).to be == [Numo::DFloat[-1, 2]]
  end

  it "passes attributes in declaration order, however the operation lists them" do
    x = ir::Value.new(0, ir.f32(2, 2))
    y = ir::Value.new(1, ir.f32(1, 2))
    op = ir.registry.fetch(:reduce_sum)
    operation = ir::Operation.new(op: op, operands: [x], attrs: {keepdims: true, axes: [0]}, results: [y])
    f = ir::Verifier.verify!(ir::Function.new(:f, [x], [operation], [y]))
    expect(ir::Interpreter.run(f, [cpu(Numo::SFloat[[1, 2], [3, 4]])], backend: :cpu).map { |a| numo(a) }).to be == [Numo::SFloat[[4, 6]]]
  end

  it "checks the arguments" do
    f = ir::Builder.function(:f, x: ir.f32(2), y: ir.f32(2)) { |b, x, y| b.add(x, y) }
    a = cpu(Numo::SFloat[1, 2])
    {
      [a] => "@f takes 2 arguments, got 1",
      [a, cpu(Numo::DFloat[1, 2])] => "@f: argument 1 should be f32[2], got f64 of shape [2]",
      [cpu(Numo::SFloat[1, 2, 3]), a] => "@f: argument 0 should be f32[2], got f32 of shape [3]",
      [a, [1.0, 2.0]] => "@f: argument 1 should be a native array of cpu, got Array",
      [a, Numo::SFloat[1, 2]] => "@f: argument 1 should be a native array of cpu, got Numo::SFloat"
    }.each do |args, message|
      expect { ir::Interpreter.run(f, args, backend: :cpu) }.to raise_exception(ArgumentError, message: be == message)
    end
  end

  it "reports an op the backend has no kernel for" do
    registry = ir::Registry.new
    registry.define(:frobnicate) do
      operands :x
      infer { |x| x }
    end
    f = ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.frobnicate(x) }
    expect { run_cpu(f, [cpu(Numo::SFloat[1, 2])]) }.to raise_exception(
      NotImplementedError, message: be == "backend cpu has no kernel for frobnicate"
    )
  end

  describe "with a backend of its own" do
    # A backend whose kernels can be made to misbehave.
    let(:backend) do
      kernels = Module.new do
        module_function

        def neg(x) = -x

        def exp(x) = x[0..0]
      end
      Module.new do
        module_function

        define_method(:ir_kernels) { kernels }
        def backend_name = :toy

        def native?(x) = x.is_a?(Numo::NArray)

        def ir_dtype(x) = NumoInterop.numo_dtype(x)
      end
    end

    it "runs the kernels it provides" do
      f = ir::Builder.function(:f, x: ir.f32(2)) { |b, x| b.neg(x) }
      expect(ir::Interpreter.run(f, [Numo::SFloat[1, 2]], backend: backend)).to be == [Numo::SFloat[-1, -2]]
    end

    it "checks every kernel's result" do
      f = ir::Builder.function(:f, x: ir.f32(2)) { |b, x| b.exp(b.neg(x)) }
      expect { ir::Interpreter.run(f, [Numo::SFloat[1, 2]], backend: backend) }.to raise_exception(
        ir::Error, message: be == "kernel toy.exp should be f32[2], got f32 of shape [1], in `%2 = exp %1 : f32[2]`"
      )
    end

    it "refuses a backend that does not run IR" do
      no_ir = Module.new do
        def self.backend_name = :plain
      end
      f = ir::Builder.function(:f, x: ir.f32(2)) { |b, x| b.neg(x) }
      expect { ir::Interpreter.run(f, [Numo::SFloat[1, 2]], backend: no_ir) }.to raise_exception(
        ArgumentError, message: be == "backend plain does not run IR"
      )
    end
  end
end
