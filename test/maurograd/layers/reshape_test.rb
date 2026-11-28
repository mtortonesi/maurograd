require "maurograd"

describe Maurograd::Layers::Reshape do
  it "reshapes each sample, keeping the batch axis, and undoes Flatten" do
    x = Maurograd::Tensor.new(Numo::SFloat.new(3, 2, 4, 4).seq, requires_grad: true)
    flat = Maurograd::Layers::Flatten.new.call(x)
    back = subject.new(2, 4, 4).call(flat)
    expect(back.shape).to be == [3, 2, 4, 4]
    expect(back.data).to be == x.data
    expect(subject.new(-1, 8).call(flat).shape).to be == [3, 4, 8]

    back.sum.backward
    expect(x.grad).to be == Numo::SFloat.ones(3, 2, 4, 4)
    expect(subject.new(2, 4, 4).parameters).to be == []
  end
end
