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
