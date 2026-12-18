require "maurograd"

describe Maurograd::Layers::Upsample2D do
  it "repeats each pixel as a scale x scale block" do
    x = Maurograd::Tensor.new(Numo::SFloat[[[[1, 2], [3, 4]]]], requires_grad: true)
    y = subject.new.call(x)
    expect(numo(y.data)).to be == Numo::SFloat[[[[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]]]]
    expect(subject.new(scale: 3).call(Maurograd::Tensor.new(Numo::SFloat.zeros(2, 5, 4, 7))).shape).to be == [2, 5, 12, 21]
    expect(subject.new.parameters).to be == []
  end

  it "sums each block's gradients back into its pixel" do
    x = Maurograd::Tensor.new(Numo::SFloat.zeros(1, 1, 2, 2), requires_grad: true)
    upstream = Numo::SFloat.new(1, 1, 4, 4).seq
    (x.upsample2d(2) * Maurograd::Tensor.new(upstream)).sum.backward
    expect(numo(x.grad)).to be == Numo::SFloat[[[[0 + 1 + 4 + 5, 2 + 3 + 6 + 7], [8 + 9 + 12 + 13, 10 + 11 + 14 + 15]]]]
  end

  it "rejects non-NCHW inputs and bad scales" do
    expect { Maurograd::Tensor.new(Numo::SFloat.zeros(2, 3)).upsample2d }.to raise_exception(ArgumentError)
    expect { subject.new(scale: 1.5) }.to raise_exception(ArgumentError)
  end
end
