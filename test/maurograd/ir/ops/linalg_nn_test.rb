require "ir_inference"

describe "IR linear algebra ops" do
  include IRInference

  let(:ir) { Maurograd::IR }

  it "multiplies 2-D matrices" do
    expect(infer(:matmul, [ir.f32(3, 4), ir.f32(4, 5)])).to be == [ir.f32(3, 5)]
    expect_rejected("matmul: expects [m, k] and [k, n] matrices, got f32[3,4] and f32[5,4]", :matmul, [ir.f32(3, 4), ir.f32(5, 4)])
    expect_rejected("matmul: expects [m, k] and [k, n] matrices, got f32[2,3,4] and f32[4,5]", :matmul, [ir.f32(2, 3, 4), ir.f32(4, 5)])
    expect(infer(:matmul, [ir.f32(4, 3), ir.f32(5, 4)], transpose_a: true, transpose_b: true)).to be == [ir.f32(3, 5)]
    expect_rejected("matmul: expects [m, k] and [n, k] matrices, got f32[3,4] and f32[4,5]", :matmul, [ir.f32(3, 4), ir.f32(4, 5)], transpose_b: true)
    expect_rejected("matmul: operand dtypes differ: f32[3,4], f64[4,5]", :matmul, [ir.f32(3, 4), ir.f64(4, 5)])
    expect_rejected("matmul: expects floating-point operands, got i32[3,4]", :matmul, [ir.i32(3, 4), ir.i32(4, 5)])
  end

  it "solves square systems, inverts and takes log-determinants of square matrices" do
    expect(infer(:solve, [ir.f64(3, 3), ir.f64(3)])).to be == [ir.f64(3)]
    expect(infer(:solve, [ir.f64(3, 3), ir.f64(3, 2)])).to be == [ir.f64(3, 2)]
    expect(infer(:inv, [ir.f32(4, 4)])).to be == [ir.f32(4, 4)]
    expect(infer(:logdet, [ir.f32(4, 4)])).to be == [ir.f32]
    expect_rejected("solve: needs b of shape [3] or [3, k], got f32[2]", :solve, [ir.f32(3, 3), ir.f32(2)])
    expect_rejected("solve: needs a square matrix, got f32[3,2]", :solve, [ir.f32(3, 2), ir.f32(3)])
    expect_rejected("inv: needs a square matrix, got f32[3]", :inv, [ir.f32(3)])
    expect_rejected("logdet: needs a square matrix, got f32[2,3]", :logdet, [ir.f32(2, 3)])
  end
end

describe "IR convolution and pooling ops" do
  include IRInference

  let(:ir) { Maurograd::IR }

  it "convolves, with output size (H + 2 padding - KH) / stride + 1" do
    expect(infer(:conv2d, [ir.f32(2, 3, 7, 7), ir.f32(4, 3, 3, 3)])).to be == [ir.f32(2, 4, 5, 5)]
    expect(infer(:conv2d, [ir.f32(2, 3, 7, 8), ir.f32(4, 3, 3, 2)], stride: 2, padding: 1)).to be == [ir.f32(2, 4, 4, 5)]
    expect_rejected("conv2d: expects x [N, C, H, W] and w [Cout, C, KH, KW], got f32[2,3,7,7] and f32[4,2,3,3]",
      :conv2d, [ir.f32(2, 3, 7, 7), ir.f32(4, 2, 3, 3)])
    expect_rejected("conv2d: a 5x5 window does not fit f32[1,1,3,3] with padding 0", :conv2d, [ir.f32(1, 1, 3, 3), ir.f32(1, 1, 5, 5)])
    expect_rejected("conv2d: stride must be positive, got 0", :conv2d, [ir.f32(1, 1, 3, 3), ir.f32(1, 1, 2, 2)], stride: 0)
    expect_rejected("conv2d: padding must be >= 0, got -1", :conv2d, [ir.f32(1, 1, 3, 3), ir.f32(1, 1, 2, 2)], padding: -1)
  end

  it "transposes convolutions, with output size (H - 1) stride - 2 padding + KH + output_padding" do
    expect(infer(:conv_transpose2d, [ir.f32(2, 4, 4, 4), ir.f32(4, 3, 3, 3)], stride: 2, padding: 1, output_padding: 1)).to be == [ir.f32(2, 3, 8, 8)]
    expect(infer(:conv_transpose2d, [ir.f32(1, 2, 3, 5), ir.f32(2, 1, 2, 3)])).to be == [ir.f32(1, 1, 4, 7)]
    expect(infer(:conv_transpose2d, [ir.f32(1, 2, 3, 3), ir.f32(2, 1, 3, 3)], stride: 2, output_padding: [0, 1])).to be == [ir.f32(1, 1, 7, 8)]
    expect_rejected("conv_transpose2d: output_padding must be in 0...2, got [2, 2]",
      :conv_transpose2d, [ir.f32(1, 2, 3, 3), ir.f32(2, 1, 3, 3)], stride: 2, output_padding: 2)
    expect_rejected("conv_transpose2d: padding 2 leaves no output for f32[1,2,1,1]",
      :conv_transpose2d, [ir.f32(1, 2, 1, 1), ir.f32(2, 1, 3, 3)], padding: 2)
    expect_rejected("conv_transpose2d: expects x [N, Cin, H, W] and w [Cin, Cout, KH, KW], got f32[1,2,3,3] and f32[3,1,3,3]",
      :conv_transpose2d, [ir.f32(1, 2, 3, 3), ir.f32(3, 1, 3, 3)])
  end

  it "gives weight gradients the weight's shape, for gradients of the output's shape" do
    expect(infer(:conv2d_weight_grad, [ir.f32(2, 3, 7, 7), ir.f32(2, 4, 4, 4)], kernel: [3, 3], stride: 2, padding: 1)).to be == [ir.f32(4, 3, 3, 3)]
    expect_rejected("conv2d_weight_grad: g should have shape [2, 4, 5, 5] for f32[2,3,7,7], got f32[2,4,4,4]",
      :conv2d_weight_grad, [ir.f32(2, 3, 7, 7), ir.f32(2, 4, 4, 4)], kernel: [3, 3])
    expect_rejected("conv2d_weight_grad: kernel must be [KH, KW], got [3]", :conv2d_weight_grad, [ir.f32(2, 3, 7, 7), ir.f32(2, 4, 5, 5)], kernel: [3])
  end

  it "pools, and gives pooling gradients the input's type" do
    expect(infer(:maxpool2d, [ir.f32(2, 3, 7, 7)], kernel: [3, 3], stride: 2, padding: 1)).to be == [ir.f32(2, 3, 4, 4)]
    expect(infer(:maxpool2d, [ir.f32(1, 2, 5, 6)], kernel: [2, 3], stride: 1)).to be == [ir.f32(1, 2, 4, 4)]
    expect(infer(:maxpool2d_grad, [ir.f32(2, 3, 4, 4), ir.f32(2, 3, 7, 7)], kernel: [3, 3], stride: 2, padding: 1)).to be == [ir.f32(2, 3, 7, 7)]
    expect_rejected("maxpool2d: missing attribute stride", :maxpool2d, [ir.f32(2, 3, 7, 7)], kernel: [2, 2])
    expect_rejected("maxpool2d: expects x [N, C, H, W], got f32[3,7,7]", :maxpool2d, [ir.f32(3, 7, 7)], kernel: [2, 2], stride: 2)
    expect_rejected("maxpool2d: kernel size must be positive, got [0, 2]", :maxpool2d, [ir.f32(1, 1, 4, 4)], kernel: [0, 2], stride: 2)
    expect_rejected("maxpool2d_grad: g should have shape [2, 3, 3, 3] for f32[2,3,7,7], got f32[2,3,4,4]",
      :maxpool2d_grad, [ir.f32(2, 3, 4, 4), ir.f32(2, 3, 7, 7)], kernel: [2, 2], stride: 2)
  end
end

describe "IR creation and random ops" do
  include IRInference

  let(:ir) { Maurograd::IR }

  it "makes scalar constants" do
    expect(infer(:constant, [], value: 0.5)).to be == [ir.f32]
    expect(infer(:constant, [], value: 2, dtype: :i32)).to be == [ir.i32]
    expect_rejected("constant: an i32 constant needs an Integer, got 2.5", :constant, [], value: 2.5, dtype: :i32)
    expect_rejected("constant: expects 0 operands (), got 1", :constant, [ir.f32], value: 1.0)
  end

  it "one-hot encodes i32 indices along a new last axis" do
    expect(infer(:one_hot, [ir.i32(5)], num_classes: 3)).to be == [ir.f32(5, 3)]
    expect(infer(:one_hot, [ir.i32(2, 4)], num_classes: 3, dtype: :f64)).to be == [ir.f64(2, 4, 3)]
    expect_rejected("one_hot: expects i32 indices, got f32[5]", :one_hot, [ir.f32(5)], num_classes: 3)
    expect_rejected("one_hot: num_classes must be positive, got 0", :one_hot, [ir.i32(5)], num_classes: 0)
  end

  it "casts to any dtype" do
    expect(infer(:cast, [ir.f32(2, 3)], dtype: :i32)).to be == [ir.i32(2, 3)]
    expect(infer(:cast, [ir.i32], dtype: :f64)).to be == [ir.f64]
  end

  it "draws floating-point random arrays" do
    expect(infer(:random_normal, [], shape: [2, 3])).to be == [ir.f32(2, 3)]
    expect(infer(:random_uniform, [], shape: [4], dtype: :f64)).to be == [ir.f64(4)]
    expect(infer(:random_bernoulli, [], shape: [], p: 0.3)).to be == [ir.f32]
    expect_rejected("random_normal: needs a floating-point dtype, got i32", :random_normal, [], shape: [2], dtype: :i32)
    expect_rejected("random_bernoulli: p must be in [0, 1], got 1.5", :random_bernoulli, [], shape: [2], p: 1.5)
    %i[random_normal random_uniform random_bernoulli].each do |name|
      op = ir.registry.fetch(name)
      expect([op.trait?(:rng), op.differentiable?]).to be == [true, false]
    end
  end

  it "has the 42 core ops of the design (its 40, sin and cos)" do
    expect(ir.registry.count { |op| !op.trait?(:extension) }).to be == 42
  end
end
