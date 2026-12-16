describe Maurograd::IR::Type do
  it "has a shape, a dtype, a rank and a size" do
    type = Maurograd::IR::Type.new([2, 3, 4], :f32)
    expect(type.shape).to be == [2, 3, 4]
    expect(type.dtype).to be == :f32
    expect(type.rank).to be == 3
    expect(type.size).to be == 24
    expect(type.scalar?).to be == false
  end

  it "describes a scalar with an empty shape" do
    type = Maurograd::IR.f32
    expect(type.shape).to be == []
    expect(type.rank).to be == 0
    expect(type.size).to be == 1
    expect(type.scalar?).to be == true
    expect(type.to_s).to be == "f32[]"
  end

  it "prints as dtype[dims]" do
    expect(Maurograd::IR.f32(32, 128).to_s).to be == "f32[32,128]"
    expect(Maurograd::IR.f64([5]).to_s).to be == "f64[5]"
    expect(Maurograd::IR.i32(0, 2).to_s).to be == "i32[0,2]"
  end

  it "compares and hashes by value" do
    a = Maurograd::IR.f32(2, 3)
    b = Maurograd::IR::Type.new(shape: [2, 3], dtype: :f32)
    expect(a).to be == b
    expect(a.hash).to be == b.hash
    expect(a).not.to be == Maurograd::IR.f64(2, 3)
    expect(a).not.to be == Maurograd::IR.f32(3, 2)
  end

  it "copies and freezes its shape" do
    shape = [2, 3]
    type = Maurograd::IR::Type.new(shape, :f32)
    shape << 4
    expect(type.shape).to be == [2, 3]
    expect(type).to be(:frozen?)
    expect(type.shape).to be(:frozen?)
  end

  it "rejects malformed shapes" do
    [[-1], [2.0], 3, nil, [[2]]].each do |shape|
      expect { Maurograd::IR::Type.new(shape, :f32) }.to raise_exception(ArgumentError, message: be =~ /shape must be/)
    end
  end

  it "rejects unknown dtypes" do
    expect { Maurograd::IR::Type.new([2], :f16) }.to raise_exception(ArgumentError, message: be =~ /unknown dtype :f16/)
    expect { Maurograd::IR::Type.new([2], "f32") }.to raise_exception(ArgumentError, message: be =~ /unknown dtype/)
  end
end

describe "Maurograd::IR type helpers" do
  let(:ir) { Maurograd::IR }

  it "tells floating-point dtypes apart" do
    expect(ir.f32(2).float?).to be == true
    expect(ir.f64.float?).to be == true
    expect(ir.i32(2).float?).to be == false
  end

  it "replaces a shape, keeping the dtype" do
    expect(ir.f64(2, 3).with_shape([6])).to be == ir.f64(6)
  end

  it "computes reduced types, with and without keepdims" do
    type = ir.f32(2, 3, 4)
    expect(type.reduce([1])).to be == ir.f32(2, 4)
    expect(type.reduce([0, 2], keepdims: true)).to be == ir.f32(1, 3, 1)
    expect(type.reduce([0, 1, 2])).to be == ir.f32
    expect(type.reduce([])).to be == type
  end

  it "broadcasts shapes as NumPy does" do
    {
      [[2, 3], [3]] => [2, 3],
      [[2, 3], [2, 1]] => [2, 3],
      [[2, 1, 4], [3, 1]] => [2, 3, 4],
      [[2, 3], []] => [2, 3],
      [[], []] => [],
      [[1], [0]] => [0],
      [[4, 1], [1, 5], [5]] => [4, 5]
    }.each do |shapes, expected|
      expect(ir.broadcast_shapes(*shapes)).to be == expected
    end
    expect(ir.broadcast_shapes([2, 3], [4])).to be == nil
    expect(ir.broadcast_shapes([0], [3])).to be == nil
  end

  it "broadcasts types, which must share their dtype" do
    expect(ir::Type.broadcast(ir.f32(2, 1), ir.f32(3))).to be == ir.f32(2, 3)
    expect { ir::Type.broadcast(ir.f32(2, 3), ir.f32(4)) }.to raise_exception(ArgumentError, message: be == "cannot broadcast f32[2,3] with f32[4]")
    expect { ir::Type.broadcast(ir.f32(2), ir.f64(2)) }.to raise_exception(ArgumentError, message: be == "operand dtypes differ: f32[2], f64[2]")
  end
end
