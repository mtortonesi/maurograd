require "ir_inference"

describe "IR shape ops" do
  include IRInference

  let(:ir) { Maurograd::IR }

  it "reshapes to a shape of the same size" do
    expect(infer(:reshape, [ir.f32(2, 3, 4)], shape: [6, 4])).to be == [ir.f32(6, 4)]
    expect(infer(:reshape, [ir.i32(1, 1)], shape: [])).to be == [ir.i32]
    expect_rejected("reshape: cannot reshape f32[2,3] (6 elements) to [4, 2] (8)", :reshape, [ir.f32(2, 3)], shape: [4, 2])
    expect_rejected("reshape: attribute shape: must be an Array of non-negative Integers, got [-1, 3]", :reshape, [ir.f32(2, 3)], shape: [-1, 3])
  end

  it "transposes by a permutation" do
    expect(infer(:transpose, [ir.f32(2, 3, 4)], perm: [2, 0, 1])).to be == [ir.f32(4, 2, 3)]
    expect(infer(:transpose, [ir.f32], perm: [])).to be == [ir.f32]
    expect_rejected("transpose: attribute perm: must be a permutation of 0...2, got [0, 2]", :transpose, [ir.f32(2, 3)], perm: [0, 2])
  end

  it "broadcasts to a larger shape only" do
    expect(infer(:broadcast_to, [ir.f32(3, 1)], shape: [2, 3, 4])).to be == [ir.f32(2, 3, 4)]
    expect(infer(:broadcast_to, [ir.f32], shape: [5])).to be == [ir.f32(5)]
    expect_rejected("broadcast_to: cannot broadcast f32[3] to [1]", :broadcast_to, [ir.f32(3)], shape: [1])
    expect_rejected("broadcast_to: cannot broadcast f32[2,3] to [3]", :broadcast_to, [ir.f32(2, 3)], shape: [3])
  end

  it "slices within the axis" do
    expect(infer(:slice, [ir.f32(2, 5)], axis: -1, start: 1, stop: 4)).to be == [ir.f32(2, 3)]
    expect(infer(:slice, [ir.f32(2, 5)], axis: 1, start: 2, stop: 2)).to be == [ir.f32(2, 0)]
    expect_rejected("slice: cannot slice 3...6 from axis 1 of f32[2,5] (needs 0 <= start <= stop <= 5)", :slice, [ir.f32(2, 5)], axis: 1, start: 3, stop: 6)
    expect_rejected("slice: cannot slice -1...2 from axis 0 of f32[2,5] (needs 0 <= start <= stop <= 2)", :slice, [ir.f32(2, 5)], axis: 0, start: -1, stop: 2)
    expect_rejected("slice: missing attribute stop", :slice, [ir.f32(2, 5)], axis: 0, start: 0)
  end

  it "pads with non-negative amounts" do
    expect(infer(:pad, [ir.f64(2, 3)], axis: 0, before: 1, after: 2)).to be == [ir.f64(5, 3)]
    expect_rejected("pad: padding must be >= 0, got -1 and 0", :pad, [ir.f32(2)], axis: 0, before: -1, after: 0)
  end

  it "concatenates any number of operands that agree off the axis" do
    expect(infer(:concat, [ir.f32(2, 1), ir.f32(2, 3), ir.f32(2, 2)], axis: 1)).to be == [ir.f32(2, 6)]
    expect(infer(:concat, [ir.i32(4)], axis: 0)).to be == [ir.i32(4)]
    expect_rejected("concat: cannot concatenate f32[2,1], f32[3,1] along axis 1", :concat, [ir.f32(2, 1), ir.f32(3, 1)], axis: 1)
    expect_rejected("concat: cannot concatenate f32[2,1], f32[2] along axis 0", :concat, [ir.f32(2, 1), ir.f32(2)], axis: 0)
    expect_rejected("concat: operand dtypes differ: f32[2], f64[2]", :concat, [ir.f32(2), ir.f64(2)], axis: 0)
    expect_rejected("concat: expects at least one operand", :concat, [], axis: 0)
  end

  it "builds concat with operands as separate arguments" do
    f = ir::Builder.function(:f, a: ir.f32(1, 2), b: ir.f32(3, 2)) { |bld, a, b| bld.concat(a, b, a, axis: 0) }
    expect(f.body.first.to_s).to be == "%2 = concat %0, %1, %0 {axis = 0} : f32[5,2]"
    expect(ir.registry.fetch(:concat).variadic?).to be == true
    expect(ir.registry.fetch(:add).variadic?).to be == false
  end
end
