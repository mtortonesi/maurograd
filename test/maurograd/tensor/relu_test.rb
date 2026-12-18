require "maurograd"

describe "Tensor#relu" do
  it "zeros out negatives and backprop passes gradient only where x>0" do
    x = Maurograd::Tensor.new(Numo::SFloat[-1.0, 0.0, 2.0], requires_grad: true)
    y = x.relu

    expect(numo(y.data)).to be == Numo::SFloat[0.0, 0.0, 2.0]

    loss = y.sum
    loss.backward

    # d/dx sum(relu(x)) is [0,0,1] for [-1,0,2]
    expect(numo(x.grad)).to be == Numo::SFloat[0.0, 0.0, 1.0]
  end
end
