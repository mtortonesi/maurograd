require "maurograd"

describe Maurograd::Ops::ConvTranspose2D do
  def tensor(values, requires_grad: false)
    Maurograd::Tensor.new(Numo::SFloat.cast(values), requires_grad: requires_grad)
  end

  # The definition, in double precision: each input pixel adds its value
  # times the kernel to the output, at stride s, cropped by the padding.
  def reference(x, w, b, s, pad, op)
    n, cin, h, wd = x.shape
    _, cout, kh, kw = w.shape
    oh = (h - 1) * s - 2 * pad + kh + op
    ow = (wd - 1) * s - 2 * pad + kw + op
    y = Numo::DFloat.zeros(n, cout, oh, ow)
    n.times do |i|
      cin.times do |c|
        h.times do |r|
          wd.times do |q|
            kh.times do |a|
              kw.times do |e|
                o1 = r * s - pad + a
                o2 = q * s - pad + e
                next unless o1.between?(0, oh - 1) && o2.between?(0, ow - 1)

                y[i, true, o1, o2] += w[c, true, a, e] * x[i, c, r, q]
              end
            end
          end
        end
      end
    end
    b ? y + Numo::DFloat.cast(b).reshape(1, cout, 1, 1) : y
  end

  # Central differences of the scalar yield(value), in double precision.
  def numeric_grad(value, h = 1e-4)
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

  it "matches the definition, for strides, paddings and output paddings" do
    Maurograd.seed!(1)
    x = Numo::DFloat.new(2, 3, 4, 5).rand_norm
    w = Numo::DFloat.new(3, 2, 3, 3).rand_norm
    b = Numo::DFloat[0.5, -1.0]
    [[1, 0, 0], [2, 1, 1], [2, 0, 1], [3, 1, 2]].each do |s, pad, op|
      y = subject.apply(tensor(x), tensor(w), tensor(b), stride: s, padding: pad, output_padding: op)
      expected = reference(x, w, b, s, pad, op)
      expect(y.shape).to be == expected.shape
      expect((Numo::DFloat.cast(y.data) - expected).abs.max).to be < 1e-5
    end
  end

  it "is the adjoint of Conv2D with the same weight" do
    # <conv2d(a, w), b> = <a, conv_transpose2d(b, w)> for every a and b.
    Maurograd.seed!(2)
    a = Numo::SFloat.new(2, 3, 8, 8).rand_norm
    w = Numo::SFloat.new(4, 3, 4, 4).rand_norm
    conv = Maurograd::Ops::Conv2D.apply(tensor(a), tensor(w), nil, 2, 1)
    b = Numo::SFloat.new(*conv.shape).rand_norm
    transposed = subject.apply(tensor(b), tensor(w), stride: 2, padding: 1)
    expect(transposed.shape).to be == a.shape
    lhs = (Numo::DFloat.cast(conv.data) * b).sum
    rhs = (Numo::DFloat.cast(transposed.data) * a).sum
    expect((lhs - rhs).abs).to be < 1e-3 * lhs.abs
  end

  it "backpropagates to the input, the weight and the bias (checked by finite differences)" do
    Maurograd.seed!(3)
    xd = Numo::DFloat.new(2, 2, 3, 3).rand_norm
    wd = Numo::DFloat.new(2, 3, 3, 3).rand_norm
    bd = Numo::DFloat[0.1, -0.2, 0.3]
    s = 2
    pad = 1
    op = 1
    upstream = Numo::DFloat.new(*reference(xd, wd, bd, s, pad, op).shape).rand_norm
    f = ->(x, w, b) { (reference(x, w, b, s, pad, op) * upstream).sum }

    x = tensor(xd, requires_grad: true)
    w = tensor(wd, requires_grad: true)
    b = tensor(bd, requires_grad: true)
    subject.apply(x, w, b, stride: s, padding: pad, output_padding: op).backward(Numo::SFloat.cast(upstream))

    expect((Numo::DFloat.cast(x.grad) - numeric_grad(xd) { |v| f.call(v, wd, bd) }).abs.max).to be < 1e-3
    expect((Numo::DFloat.cast(w.grad) - numeric_grad(wd) { |v| f.call(xd, v, bd) }).abs.max).to be < 1e-3
    expect((Numo::DFloat.cast(b.grad) - numeric_grad(bd) { |v| f.call(xd, wd, v) }).abs.max).to be < 1e-3
  end

  it "computes only the gradients that are needed" do
    x = tensor(Numo::SFloat.new(1, 2, 3, 3).rand_norm)
    w = tensor(Numo::SFloat.new(2, 1, 2, 2).rand_norm, requires_grad: true)
    subject.apply(x, w, stride: 2).sum.backward
    expect(w.grad.shape).to be == [2, 1, 2, 2]
    expect(x.grad).to be_nil
  end

  it "checks its arguments" do
    x = tensor(Numo::SFloat.zeros(1, 2, 3, 3))
    w = tensor(Numo::SFloat.zeros(2, 1, 3, 3))
    expect { subject.apply(x, tensor(Numo::SFloat.zeros(3, 1, 3, 3))) }.to raise_exception(ArgumentError)
    expect { subject.apply(x, w, stride: 2, output_padding: 2) }.to raise_exception(ArgumentError)
    expect { subject.apply(x, w, tensor([0.0, 0.0])) }.to raise_exception(ArgumentError)
    expect { subject.apply(tensor(Numo::SFloat.zeros(1, 2, 1, 1)), w, padding: 2) }.to raise_exception(ArgumentError)
  end
end

describe Maurograd::Layers::ConvTranspose2D do
  it "upsamples 7 to 14 to 28, as an MNIST decoder does" do
    up1 = subject.new(8, 4, 4, stride: 2, padding: 1, seed: 1)
    up2 = subject.new(4, 1, 4, stride: 2, padding: 1, seed: 2)
    x = Maurograd::Tensor.new(Numo::SFloat.new(3, 8, 7, 7).rand_norm)
    y = up2.call(up1.call(x).relu)
    expect(y.shape).to be == [3, 1, 28, 28]
    expect(up1.parameters.map(&:shape)).to be == [[8, 4, 4, 4], [4]]

    # output_padding picks the odd size instead: 7 -> 13 or 14 with K = 3.
    expect(subject.new(8, 4, 3, stride: 2, padding: 1).call(x).shape).to be == [3, 4, 13, 13]
    expect(subject.new(8, 4, 3, stride: 2, padding: 1, output_padding: 1).call(x).shape).to be == [3, 4, 14, 14]
  end

  it "trains: a decoder learns to draw a fixed image" do
    Maurograd.seed!(4)
    layer = subject.new(2, 1, 4, stride: 2, padding: 1, seed: 3)
    z = Maurograd::Tensor.new(Numo::SFloat.new(4, 2, 3, 3).rand_norm)
    target = Maurograd::Tensor.new(Numo::SFloat.new(4, 1, 6, 6).rand)
    optimizer = Maurograd::Optim::Adam.new(layer.parameters, lr: 0.05)
    losses = 200.times.map do
      optimizer.zero_grad
      loss = Maurograd::Losses::MSE.apply(layer.call(z), target)
      loss.backward
      optimizer.step
      loss.item
    end
    expect(losses.last).to be < losses.first / 4
  end
end
