require "maurograd"

describe "Tensor#flatten" do
  it "flattens [N, ...] to [N, D] and backprop reshapes gradients correctly" do
    x = Maurograd::Tensor.new(Numo::SFloat.new(2, 3, 4).seq, requires_grad: true)

    y = x.flatten
    expect(y.shape).to be == [2, 12]

    loss = y.sum
    loss.backward

    expect(x.grad.shape).to be == [2, 3, 4]
    expect(numo(x.grad)).to be == Numo::SFloat.ones(2, 3, 4)
  end
end
