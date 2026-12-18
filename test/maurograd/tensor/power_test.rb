describe "Tensor#**" do
  it "should correctly compute a simple loss function" do
    # Assuming the necessary files are loaded
    x = Maurograd::Tensor.new(Numo::SFloat[2, 3], requires_grad: true)

    # Forward pass: L = sum(x^2)
    x_squared = x**2
    loss = x_squared.sum

    expect(numo(loss.data)).to be == 13.0

    # Backward pass
    loss.backward

    expect(numo(x.grad)).to be == Numo::SFloat[4.0, 6.0]
  end
end
