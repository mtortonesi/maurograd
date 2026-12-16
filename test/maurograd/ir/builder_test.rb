describe Maurograd::IR::Builder do
  let(:ir) { Maurograd::IR }

  it "builds a verified function from a block, with ops as methods" do
    f = ir::Builder.function(:forward, x: ir.f32(4, 3), bias: ir.f32(3)) do |b, x, bias|
      b.reduce_sum(b.tanh(b.add(x, bias)), axes: -1, keepdims: true)
    end
    expect(f.to_s).to be == <<~IR
      func @forward(%0: f32[4,3], %1: f32[3]) -> f32[4,1] {
        %2 = add %0, %1 : f32[4,3]
        %3 = tanh %2 : f32[4,3]
        %4 = reduce_sum %3 {axes = [1], keepdims = true} : f32[4,1]
        return %4
      }
    IR
    expect(f.body.map(&:op)).to be == [ir.registry.fetch(:add), ir.registry.fetch(:tanh), ir.registry.fetch(:reduce_sum)]
  end

  it "returns several values" do
    f = ir::Builder.function(:two, x: ir.f64(2)) { |b, x| [b.exp(x), x] }
    expect(f.returns.map(&:to_s)).to be == ["%1", "%0"]
  end

  it "emits ops by name or by definition, step by step" do
    b = ir::Builder.new
    x = b.param(ir.f32(2, 2))
    y = b.emit(:neg, x)
    z = b.emit(ir.registry.fetch(:mul), x, y)
    f = b.finish("steps", z)
    expect(f.name).to be == :steps
    expect(f.body.map(&:name)).to be == [:neg, :mul]
  end

  it "returns an Array for ops with several results" do
    registry = ir::Registry.new
    registry.define(:split2) do
      operands :x
      infer { |x| [x.with_shape([1]), x.with_shape([x.shape[0] - 1])] }
    end
    f = ir::Builder.function(:f, registry: registry, x: ir.f32(3)) { |b, x| b.split2(x) }
    expect(f.to_s).to be == <<~IR
      func @f(%0: f32[3]) -> (f32[1], f32[2]) {
        %1, %2 = split2 %0 : f32[1], f32[2]
        return %1, %2
      }
    IR
  end

  it "passes on the op's errors" do
    expect do
      ir::Builder.function(:f, x: ir.f32(2, 3), y: ir.f32(4)) { |b, x, y| b.add(x, y) }
    end.to raise_exception(ArgumentError, message: be == "add: cannot broadcast f32[2,3] with f32[4]")
    expect do
      ir::Builder.function(:f, x: ir.f32(2, 3)) { |b, x| b.reduce_sum(x, axis: 0) }
    end.to raise_exception(ArgumentError, message: be == "reduce_sum: unknown attribute axis")
  end

  it "rejects operands that are not values of the function" do
    other = ir::Value.new(5, ir.f32(2))
    expect do
      ir::Builder.function(:f, x: ir.f32(2)) { |b, x| b.add(x, other) }
    end.to raise_exception(ArgumentError, message: be =~ /add: operand .* is not a value of this function/)
    expect do
      ir::Builder.function(:f, x: ir.f32(2)) { |b, x| b.add(x, 1.0) }
    end.to raise_exception(ArgumentError, message: be =~ /add: operand 1.0 is not a value/)
  end

  it "rejects unknown ops and returned values from elsewhere" do
    b = ir::Builder.new
    x = b.param(ir.f32(2))
    expect(b.respond_to?(:add)).to be == true
    expect(b.respond_to?(:frobnicate)).to be == false
    expect { b.frobnicate(x) }.to raise_exception(NoMethodError)
    expect { b.emit(:frobnicate, x) }.to raise_exception(KeyError, message: be == "unknown op :frobnicate")
    expect { b.finish(:f, ir::Value.new(9, ir.f32(2))) }.to raise_exception(ir::VerificationError, message: be =~ /%9 is used before it is defined/)
  end

  it "has no method of its own named like an op" do
    expect(Maurograd::IR::Builder.instance_methods & ir.registry.names).to be == []
    expect(Maurograd::IR::Builder.private_instance_methods & ir.registry.names).to be == []
  end
end
