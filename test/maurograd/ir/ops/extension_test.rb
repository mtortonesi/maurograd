require "ir_inference"

describe "IR extension ops" do
  include IRInference

  let(:ir) { Maurograd::IR }

  it "are the extension ops of the design, each with a decomposition" do
    extension = ir.registry.select { |op| op.trait?(:extension) }
    expect(extension.map(&:name)).to be == %i[relu relu_grad tanh_grad logistic_grad logsumexp log_softmax batchnorm2d batchnorm2d_grad batchnorm2d_statistics group_norm group_norm_grad]
    expect(extension.all?(&:decompose_rule)).to be == true
    expect(ir.registry.count { |op| !op.trait?(:extension) }).to be == 42
  end

  it "infers relu, logsumexp and log_softmax types" do
    expect(infer(:relu, [ir.f32(2, 3)])).to be == [ir.f32(2, 3)]
    expect(infer(:relu_grad, [ir.f32(2, 3), ir.f32(2, 3)])).to be == [ir.f32(2, 3)]
    expect_rejected("relu_grad: g should have x's type f32[2,3], got f32[3]", :relu_grad, [ir.f32(3), ir.f32(2, 3)])
    expect(infer(:tanh_grad, [ir.f64(2, 3), ir.f64(2, 3)])).to be == [ir.f64(2, 3)]
    expect_rejected("logistic_grad: g should have y's type f32[2,3], got f64[2,3]", :logistic_grad, [ir.f64(2, 3), ir.f32(2, 3)])
    expect(infer(:logsumexp, [ir.f32(2, 3, 4)])).to be == [ir.f32]
    expect(infer(:logsumexp, [ir.f32(2, 3, 4)], axes: [0, 2], keepdims: true)).to be == [ir.f32(1, 3, 1)]
    expect(infer(:log_softmax, [ir.f64(2, 3)])).to be == [ir.f64(2, 3)]
    expect(ir.registry.fetch(:log_softmax).normalize_attrs([ir.f32(2, 3)])).to be == {axis: 1}
    expect_rejected("log_softmax: attribute axis: axis 2 is out of range for rank 2", :log_softmax, [ir.f32(2, 3)], axis: 2)
  end

  it "infers normalizations and their gradients" do
    x = ir.f32(2, 4, 3, 3)
    c = ir.f32(4)
    expect(infer(:batchnorm2d, [x, c, c])).to be == [x]
    expect(infer(:batchnorm2d_grad, [x, x, c])).to be == [x, c, c]
    expect(infer(:batchnorm2d_statistics, [x])).to be == [c, c]
    expect(infer(:group_norm, [ir.f32(2, 4, 7), c, c], groups: 2)).to be == [ir.f32(2, 4, 7)]
    expect(infer(:group_norm_grad, [x, x, c], groups: 4)).to be == [x, c, c]
    expect(ir.registry.fetch(:batchnorm2d).normalize_attrs([x, c, c])).to be == {eps: 1e-5}
  end

  it "rejects normalizations of the wrong shapes" do
    x = ir.f32(2, 4, 3, 3)
    c = ir.f32(4)
    expect_rejected("batchnorm2d: expects x [N, C, H, W], gamma [C] and beta [C], got f32[2,4,3], f32[4] and f32[4]",
      :batchnorm2d, [ir.f32(2, 4, 3), c, c])
    expect_rejected("batchnorm2d: expects x [N, C, H, W], gamma [C] and beta [C], got f32[2,4,3,3], f32[3] and f32[4]",
      :batchnorm2d, [x, ir.f32(3), c])
    expect_rejected("batchnorm2d_grad: g should have x's type f32[2,4,3,3], got f32[1,4,3,3]", :batchnorm2d_grad, [ir.f32(1, 4, 3, 3), x, c])
    expect_rejected("batchnorm2d_statistics: expects x [N, C, H, W], got f32[2,4,3]", :batchnorm2d_statistics, [ir.f32(2, 4, 3)])
    expect_rejected("group_norm: 4 channels do not split into 3 groups", :group_norm, [x, c, c], groups: 3)
    expect_rejected("group_norm: groups must be positive, got 0", :group_norm, [x, c, c], groups: 0)
    expect_rejected("group_norm: expects x [N, C, ...], gamma [C] and beta [C], got f32[4], f32[4] and f32[4]", :group_norm, [c, c, c], groups: 1)
    expect_rejected("group_norm: missing attribute groups", :group_norm, [x, c, c])
    expect_rejected("batchnorm2d: operand dtypes differ: f32[2,4,3,3], f64[4], f32[4]", :batchnorm2d, [x, ir.f64(4), c])
  end
end
