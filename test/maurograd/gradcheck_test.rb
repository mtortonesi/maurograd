require "gradcheck"

# Finite-difference gradient checks for every differentiable operation, on
# the CPU backend (see fixtures/gradcheck.rb). Ops whose forward runs a
# float32 C kernel are checked in float32, with looser tolerances.
describe "Gradient checks" do
  include GradCheck

  f32 = {dtype: :f32}.freeze

  with "arithmetic" do
    [
      [[2, 3], [2, 3]],
      [[2, 3], [3]],
      [[2, 3], [2, 1]],
      [[2, 1, 4], [3, 1]],
      [[2, 3], []]
    ].each do |sa, sb|
      it "adds #{sa} and #{sb}" do
        gradcheck([sa, sb]) { |a, b| a + b }
      end

      it "subtracts #{sa} and #{sb}" do
        gradcheck([sa, sb]) { |a, b| a - b }
      end

      it "multiplies #{sa} and #{sb}" do
        gradcheck([sa, sb]) { |a, b| a * b }
      end

      it "divides #{sa} by #{sb}" do
        gradcheck([sa, sb], range: 0.5..2.0) { |a, b| a / b }
      end
    end

    it "mixes tensors and scalars" do
      gradcheck([[2, 3]]) { |a| ((a - 2.0) * 3.0 / 4.0) + 1.0 }
    end

    it "negates" do
      gradcheck([[2, 3]]) { |a| -a }
    end

    [2, 3, 0.5, -1.5].each do |p|
      it "raises to the power #{p}" do
        gradcheck([[2, 3]], range: 0.5..2.0) { |a| a**p }
      end
    end

    it "multiplies matrices" do
      gradcheck([[2, 3], [3, 4]]) { |a, b| a.matmul(b) }
    end
  end

  with "reductions" do
    [nil, 0, 1, -1, [0, 2]].each do |axis|
      [false, true].each do |keepdims|
        it "sums over #{axis.inspect}, keepdims #{keepdims}" do
          gradcheck([[2, 3, 4]]) { |a| a.sum(axis: axis, keepdims: keepdims) }
        end

        it "averages over #{axis.inspect}, keepdims #{keepdims}" do
          gradcheck([[2, 3, 4]]) { |a| a.mean(axis: axis, keepdims: keepdims) }
        end

        it "takes logsumexp over #{axis.inspect}, keepdims #{keepdims}" do
          gradcheck([[2, 3, 4]], range: -3.0..3.0) { |a| a.logsumexp(axis: axis, keepdims: keepdims) }
        end
      end
    end

    [-1, 0, 1].each do |axis|
      it "takes log_softmax over axis #{axis}" do
        gradcheck([[2, 3, 4]], range: -3.0..3.0) { |a| a.log_softmax(axis: axis) }
      end

      it "takes softmax over axis #{axis}" do
        gradcheck([[2, 3, 4]], range: -3.0..3.0) { |a| a.softmax(axis: axis) }
      end
    end
  end

  with "elementwise functions" do
    it("exp") { gradcheck([[2, 3]]) { |a| a.exp } }
    it("log") { gradcheck([[2, 3]], range: 0.2..3.0) { |a| a.log } }
    it("sigmoid") { gradcheck([[2, 3]], range: -4.0..4.0) { |a| a.sigmoid } }
    it("tanh") { gradcheck([[2, 3]], range: -3.0..3.0) { |a| a.tanh } }
    it("silu") { gradcheck([[2, 3]], range: -4.0..4.0) { |a| a.silu } }
    it("softplus") { gradcheck([[2, 3]], range: -4.0..4.0) { |a| a.softplus } }
    it("log_sigmoid") { gradcheck([[2, 3]], range: -4.0..4.0) { |a| a.log_sigmoid } }
    it("relu") { gradcheck([[3, 4]], away_from: [0.0], **f32) { |a| a.relu } }

    it "leaky_relu" do
      gradcheck([[3, 4]], away_from: [0.0]) { |a| a.leaky_relu(negative_slope: 0.1) }
    end

    it "clamp" do
      gradcheck([[3, 4]], away_from: [-0.5, 0.5]) { |a| a.clamp(min: -0.5, max: 0.5) }
    end

    it "clamp with a minimum only" do
      gradcheck([[3, 4]], away_from: [0.0]) { |a| a.clamp(min: 0.0) }
    end
  end

  with "shape operations" do
    it("reshape") { gradcheck([[2, 3, 4]]) { |a| a.reshape(4, 6) } }
    it("reshape with -1") { gradcheck([[2, 3, 4]]) { |a| a.reshape(-1, 2) } }
    it("flatten") { gradcheck([[2, 3, 2, 2]]) { |a| a.flatten } }
    it("transpose") { gradcheck([[2, 3, 4]]) { |a| a.transpose } }
    it("transpose of two given axes") { gradcheck([[2, 3, 4]]) { |a| a.transpose(0, 2) } }
    it("permute") { gradcheck([[2, 3, 4]]) { |a| a.permute(2, 0, 1) } }
    it("slice") { gradcheck([[3, 5]]) { |a| a.slice(1, 1...4) } }
    it("chunk") { gradcheck([[4, 3]]) { |a| a.chunk(2).first * 2.0 + a.chunk(2).last } }

    it "concat" do
      gradcheck([[2, 3], [2, 2]]) { |a, b| Maurograd.concat([a, b], axis: 1) }
    end

    it "concat of a tensor with itself" do
      gradcheck([[2, 3]]) { |a| Maurograd.concat([a, a * 2.0], axis: 0) }
    end

    it "upsample2d" do
      gradcheck([[1, 2, 2, 3]]) { |a| a.upsample2d(2) }
    end
  end

  with "linear algebra" do
    # Diagonally dominant, so well conditioned and with a positive
    # determinant.
    well_conditioned = lambda do |a|
      n = a.shape.first
      a + Maurograd::Tensor.new(HostArrays.host_array(Array.new(n * n) { |k| (k % (n + 1)).zero? ? 3.0 : 0.0 }, [n, n], :f64))
    end

    it "logdet" do
      gradcheck([[3, 3]]) { |a| well_conditioned.call(a).logdet }
    end

    it "solve" do
      gradcheck([[3, 3], [3, 2]]) { |a, b| well_conditioned.call(a).solve(b) }
    end

    it "linear with bias" do
      gradcheck([[2, 3], [4, 3], [4]]) { |x, w, b| x.linear(w, b) }
    end

    it "linear without bias" do
      gradcheck([[2, 3], [4, 3]]) { |x, w| x.linear(w) }
    end
  end

  with "convolutions and pooling" do
    [[1, 0], [1, 1], [2, 1]].each do |stride, padding|
      it "conv2d with stride #{stride}, padding #{padding}" do
        gradcheck([[2, 2, 5, 5], [3, 2, 3, 3], [3]], **f32) do |x, w, b|
          x.conv2d(w, b, stride: stride, padding: padding)
        end
      end
    end

    it "conv2d without bias" do
      gradcheck([[1, 2, 4, 4], [2, 2, 3, 3]], **f32) { |x, w| x.conv2d(w) }
    end

    [[1, 0, 0], [2, 1, 0], [2, 1, 1]].each do |stride, padding, output_padding|
      it "conv_transpose2d with stride #{stride}, padding #{padding}, output_padding #{output_padding}" do
        gradcheck([[2, 3, 3, 3], [3, 2, 3, 3], [2]], **f32) do |x, w, b|
          x.conv_transpose2d(w, b, stride: stride, padding: padding, output_padding: output_padding)
        end
      end
    end

    # Distinct values, far apart compared to eps, so that perturbing one
    # element never changes which one is the maximum of a window.
    distinct = ->(shape, seed) { HostArrays.host_array(Array(0...shape.reduce(:*)).shuffle(random: Random.new(seed)).map { |v| v * 0.1 }, shape) }

    [[2, nil, 0], [3, 2, 1], [[2, 3], 1, 0]].each do |kernel, stride, padding|
      it "maxpool2d with kernel #{kernel}, stride #{stride.inspect}, padding #{padding}" do
        gradcheck([distinct.call([2, 2, 5, 6], 1)], **f32) do |x|
          x.maxpool2d(kernel, stride: stride, padding: padding)
        end
      end
    end
  end

  with "normalization" do
    it "batchnorm2d in training mode" do
      gradcheck([[3, 2, 2, 2], [2], [2]], **f32) do |x, gamma, beta|
        bn = Maurograd::Layers::BatchNorm2D.new(2)
        bn.gamma = gamma
        bn.beta = beta
        bn.call(x)
      end
    end

    it "batchnorm2d in eval mode" do
      gradcheck([[3, 2, 2, 2], [2], [2]], **f32) do |x, gamma, beta|
        bn = Maurograd::Layers::BatchNorm2D.new(2).eval
        bn.gamma = gamma
        bn.beta = beta
        bn.running_mean = native([0.1, -0.2])
        bn.running_var = native([0.5, 2.0])
        bn.call(x)
      end
    end

    it "group_norm" do
      gradcheck([[2, 4, 2, 3], [4], [4]], **f32) do |x, gamma, beta|
        Maurograd::Eager.emitter(x.backend).group_norm(x, gamma, beta, groups: 2)
      end
    end
  end

  with "dropout" do
    it "dropout in training mode, with a fixed mask" do
      gradcheck([[4, 5]]) do |x|
        Maurograd.seed!(7)
        Maurograd::IR::Compositions.dropout(Maurograd::Eager.emitter(x.backend), x, p: 0.3, training: true)
      end
    end
  end

  with "losses" do
    it "mse" do
      target = Maurograd::Tensor.new(Maurograd.rand(3, 4, backend: :cpu).data.then { |a| Maurograd::CPU.cast(a, :f64) })
      gradcheck([[3, 4], target]) { |pred, t| Maurograd::Losses::MSE.apply(pred, t) }
    end

    it "bce" do
      target = Maurograd::Tensor.new(Maurograd::CPU.array([[0, 1, 1], [1, 0, 0]], :f64))
      gradcheck([[2, 3]], range: 0.1..0.9) { |pred| Maurograd::Losses::BCE.apply(pred, target) }
    end

    [:mean, :sum].each do |reduction|
      it "bce_with_logits with reduction #{reduction}" do
        target = Maurograd::Tensor.new(Maurograd::CPU.array([[0, 1, 1], [1, 0, 0]], :f64))
        gradcheck([[2, 3]], range: -3.0..3.0) do |logits|
          Maurograd::Losses::BCEWithLogits.apply(logits, target, reduction: reduction)
        end
      end
    end

    it "cross_entropy_with_logits" do
      target = Maurograd::Tensor.new(Maurograd::CPU.array([0, 2, 1], :i32))
      gradcheck([[3, 4]], range: -3.0..3.0) do |logits|
        Maurograd::Losses::CrossEntropyWithLogits.apply(logits, target)
      end
    end
  end
end
