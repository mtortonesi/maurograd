describe Maurograd::IR::Function do
  # Stand-ins for the op registry's definitions: anything with a #name.
  let(:op) { Data.define(:name) }
  let(:x) { Maurograd::IR::Value.new(0, Maurograd::IR.f32(2, 3)) }
  let(:y) { Maurograd::IR::Value.new(1, Maurograd::IR.f32(2, 3)) }
  let(:sum) { Maurograd::IR::Value.new(2, Maurograd::IR.f32(2, 3)) }
  let(:add) { Maurograd::IR::Operation.new(op: op.new(:add), operands: [x, y], results: [sum]) }

  describe Maurograd::IR::Value do
    it "has an id and a type, and prints as %id" do
      expect(x.id).to be == 0
      expect(x.type).to be == Maurograd::IR.f32(2, 3)
      expect(x.shape).to be == [2, 3]
      expect(x.dtype).to be == :f32
      expect(x.to_s).to be == "%0"
    end

    it "compares by id and type" do
      expect(x).to be == Maurograd::IR::Value.new(id: 0, type: Maurograd::IR.f32(2, 3))
      expect(x).not.to be == y
    end

    it "rejects a bad id or type" do
      expect { Maurograd::IR::Value.new(-1, Maurograd::IR.f32) }.to raise_exception(ArgumentError, message: be =~ /non-negative Integer/)
      expect { Maurograd::IR::Value.new(1.0, Maurograd::IR.f32) }.to raise_exception(ArgumentError, message: be =~ /non-negative Integer/)
      expect { Maurograd::IR::Value.new(1, [2, 3]) }.to raise_exception(ArgumentError, message: be =~ /IR::Type/)
    end
  end

  describe Maurograd::IR::Operation do
    it "has an op, operands, attributes and results" do
      expect(add.name).to be == :add
      expect(add.operands).to be == [x, y]
      expect(add.attrs).to be == {}
      expect(add.results).to be == [sum]
      expect(add.to_s).to be == "%2 = add %0, %1 : f32[2,3]"
    end

    it "deep-freezes copies of its attributes and lists" do
      axes = [0, 1]
      attrs = {axes: axes, name: +"s"}
      operands = [x]
      operation = Maurograd::IR::Operation.new(op: op.new(:reduce_sum), operands: operands, attrs: attrs, results: [sum])
      axes << 2
      operands << y
      expect(operation.attrs).to be == {axes: [0, 1], name: "s"}
      expect(operation.operands).to be == [x]
      expect(operation.attrs).to be(:frozen?)
      expect(operation.attrs[:axes]).to be(:frozen?)
      expect(operation.attrs[:name]).to be(:frozen?)
      expect(operation.operands).to be(:frozen?)
      expect(operation.results).to be(:frozen?)
    end

    it "compares equal to an operation with equal parts" do
      a = Maurograd::IR::Operation.new(op: op.new(:reduce_sum), operands: [x], attrs: {axes: [0], keepdims: true}, results: [sum])
      b = Maurograd::IR::Operation.new(op: op.new(:reduce_sum), operands: [x], attrs: {keepdims: true, axes: [0]}, results: [sum])
      expect(a).to be == b
      expect(a.hash).to be == b.hash
    end

    it "accepts plain data as attributes" do
      attrs = {i: 1, f: 0.5, t: true, f2: false, n: nil, s: :f32, str: "x", nested: [[1, 2], [3]]}
      operation = Maurograd::IR::Operation.new(op: op.new(:any), operands: [], attrs: attrs, results: [sum])
      expect(operation.attrs).to be == attrs
    end

    it "rejects attributes that are not plain data" do
      expect do
        Maurograd::IR::Operation.new(op: op.new(:constant), operands: [], attrs: {value: Numo::SFloat[1, 2]}, results: [sum])
      end.to raise_exception(ArgumentError, message: be =~ /attribute value must be plain data/)
      expect do
        Maurograd::IR::Operation.new(op: op.new(:constant), operands: [], attrs: {"value" => 1}, results: [sum])
      end.to raise_exception(ArgumentError, message: be =~ /attribute names must be Symbols/)
    end

    it "rejects an op without a Symbol name, and operands that are not Values" do
      expect do
        Maurograd::IR::Operation.new(op: :add, operands: [x, y], results: [sum])
      end.to raise_exception(ArgumentError, message: be =~ /op must respond to #name/)
      expect do
        Maurograd::IR::Operation.new(op: op.new(:add), operands: [x, 1], results: [sum])
      end.to raise_exception(ArgumentError, message: be =~ /operands must be an Array of IR::Value/)
      expect do
        Maurograd::IR::Operation.new(op: op.new(:add), operands: [x, y], results: sum)
      end.to raise_exception(ArgumentError, message: be =~ /results must be an Array of IR::Value/)
    end
  end

  it "has a name, parameters, a body and returned values" do
    function = Maurograd::IR::Function.new("f", [x, y], [add], [sum])
    expect(function.name).to be == :f
    expect(function.params).to be == [x, y]
    expect(function.body).to be == [add]
    expect(function.returns).to be == [sum]
    expect(function.body).to be(:frozen?)
  end

  it "rejects a body that is not made of Operations" do
    expect do
      Maurograd::IR::Function.new(:f, [x, y], [:add], [sum])
    end.to raise_exception(ArgumentError, message: be =~ /body must be an Array of IR::Operation/)
    expect do
      Maurograd::IR::Function.new(1, [x, y], [add], [sum])
    end.to raise_exception(ArgumentError, message: be =~ /function name/)
  end
end
