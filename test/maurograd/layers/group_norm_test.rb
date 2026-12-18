require "maurograd"

describe Maurograd::Layers::GroupNorm do
  # The definition, in double precision.
  def reference(x, groups, gamma, beta, eps = 1e-5)
    n, c = x.shape
    g = x.reshape(n, groups, x.size / (n * groups))
    mean = g.mean(axis: 2, keepdims: true)
    var = ((g - mean)**2).mean(axis: 2, keepdims: true)
    y = ((g - mean) / Numo::NMath.sqrt(var + eps)).reshape(*x.shape)
    shape = [1, c] + [1] * (x.ndim - 2)
    y * gamma.reshape(*shape) + beta.reshape(*shape)
  end

  def numeric_grad(value, h = 1e-3)
    grad = Numo::DFloat.zeros(*value.shape)
    value.size.times do |i|
      plus = value.dup
      minus = value.dup
      plus[i] += h
      minus[i] -= h
      grad[i] = (yield(plus) - yield(minus)) / (2 * h)
    end
    grad
  end

  it "normalizes each sample's groups of channels, then scales and shifts each channel" do
    Maurograd.seed!(1)
    x = Numo::DFloat.new(3, 6, 4, 5).rand_norm * 3 + 2
    [1, 2, 3, 6].each do |groups|
      layer = subject.new(groups, 6)
      layer.gamma.data = Numo::SFloat.new(6).rand_norm
      layer.beta.data = Numo::SFloat.new(6).rand_norm
      y = layer.call(Maurograd::Tensor.new(Numo::SFloat.cast(x)))
      expected = reference(x, groups, Numo::DFloat.cast(layer.gamma.data), Numo::DFloat.cast(layer.beta.data))
      expect((Numo::DFloat.cast(y.data) - expected).abs.max).to be < 1e-4
    end
    # Without the affine part, each group has mean 0 and variance 1.
    y = Numo::DFloat.cast(subject.new(2, 6, affine: false).call(Maurograd::Tensor.new(Numo::SFloat.cast(x))).data).reshape(3, 2, 60)
    expect(y.mean(axis: 2).abs.max).to be < 1e-5
    expect((y.var(axis: 2) * 59 / 60 - 1).abs.max).to be < 1e-3
    expect(subject.new(2, 6, affine: false).parameters).to be == []
  end

  it "works on [N, C] and [N, C, L] tensors too, and is the same in training and evaluation" do
    x = Maurograd::Tensor.new(Numo::SFloat.new(4, 6, 7).rand_norm)
    layer = subject.new(3, 6)
    a = layer.call(x).data
    layer.eval
    expect(layer.call(x).data).to be == a
    expect(layer.call(Maurograd::Tensor.new(Numo::SFloat.new(4, 6).rand_norm)).shape).to be == [4, 6]
  end

  it "has the gradients of the definition, for the input, gamma and beta" do
    Maurograd.seed!(2)
    x = Numo::DFloat.new(2, 4, 3, 3).rand_norm
    gamma = Numo::DFloat.new(4).rand_norm
    beta = Numo::DFloat.new(4).rand_norm
    upstream = Numo::DFloat.new(2, 4, 3, 3).rand_norm

    layer = subject.new(2, 4)
    layer.gamma.data = Numo::SFloat.cast(gamma)
    layer.beta.data = Numo::SFloat.cast(beta)
    input = Maurograd::Tensor.new(Numo::SFloat.cast(x), requires_grad: true)
    (layer.call(input) * Maurograd::Tensor.new(Numo::SFloat.cast(upstream))).sum.backward

    loss = ->(xx, gg, bb) { (reference(xx, 2, gg, bb) * upstream).sum }
    {input.grad => numeric_grad(x) { |v| loss.call(v, gamma, beta) },
     layer.gamma.grad => numeric_grad(gamma) { |v| loss.call(x, v, beta) },
     layer.beta.grad => numeric_grad(beta) { |v| loss.call(x, gamma, v) }}.each do |got, want|
      expect((Numo::DFloat.cast(got) - want).abs.max).to be < 2e-3 * [want.abs.max, 1].max
    end
  end

  it "has the same input gradient without the affine part as with gamma = 1, beta = 0" do
    x = Numo::SFloat.new(2, 4, 3, 3).rand_norm
    upstream = Maurograd::Tensor.new(Numo::SFloat.new(2, 4, 3, 3).rand_norm)
    grads = [true, false].map do |affine|
      input = Maurograd::Tensor.new(x, requires_grad: true)
      (subject.new(2, 4, affine: affine).call(input) * upstream).sum.backward
      input.grad
    end
    expect((numo(grads[0]) - numo(grads[1])).abs.max).to be < 1e-6
  end

  it "has a C kernel that checks its arguments" do
    x = cpu(Numo::SFloat.zeros(2, 6, 2, 2))
    ones = cpu(Numo::SFloat.ones(6))
    expect { Maurograd::CPU.group_norm(x, ones, nil, 4, 1e-5) }.to raise_exception(ArgumentError, message: be =~ /multiple/)
    expect { Maurograd::CPU.group_norm(x, cpu(Numo::SFloat.ones(5)), nil, 3, 1e-5) }.to raise_exception(ArgumentError, message: be =~ /6 elements/)
    _, x_hat, inv = Maurograd::CPU.group_norm(x, ones, nil, 3, 1e-5)
    expect { Maurograd::CPU.group_norm_grad(cpu(Numo::SFloat.zeros(2, 6, 2)), x_hat, inv, ones, 3) }.to raise_exception(ArgumentError, message: be =~ /differ in shape/)
  end

  it "rejects channel counts that don't divide into the groups, and inputs with other channel counts" do
    expect { subject.new(4, 6) }.to raise_exception(ArgumentError, message: be =~ /multiple of num_groups/)
    expect { subject.new(2, 6).call(Maurograd::Tensor.new(Numo::SFloat.zeros(1, 4, 2, 2))) }.to raise_exception(ArgumentError, message: be =~ /expects/)
  end
end
