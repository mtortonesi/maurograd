# test/maurograd/layers/conv2d_bias_grad_check.rb
require "maurograd/tensor"
require "maurograd/layers/conv2d"

describe "Conv2D Bias Gradient Check" do
  it "matches numerical gradient for one bias element" do
    epsilon = 1e-4
    tolerance = 1e-5

    conv = float64!(Maurograd::Layers::Conv2D.new(1, 1, 2, stride: 1, padding: 0))

    # deterministic weights, deterministic bias start
    conv.weights.data = cpu(Numo::DFloat.ones(1, 1, 2, 2))
    conv.bias.data = cpu(Numo::DFloat.zeros(1))

    x = Maurograd::Tensor.new(Numo::DFloat.new(1, 1, 3, 3).rand, requires_grad: true)

    # --- Analytic gradient ---
    out = conv.forward(x)
    loss = (out**2).sum
    loss.backward

    # Bias has shape [1] here, we check element 0
    grad_analytic = numo(conv.bias.grad)[0]

    # --- Numerical gradient ---
    original = numo(conv.bias.data)[0]

    # L(b + eps)
    set_element(conv.bias, [0], original + epsilon)
    out_plus = conv.forward(x)
    loss_plus = (out_plus**2).sum.item

    # L(b - eps)
    set_element(conv.bias, [0], original - epsilon)
    out_minus = conv.forward(x)
    loss_minus = (out_minus**2).sum.item

    # restore
    set_element(conv.bias, [0], original)

    grad_numeric = (loss_plus - loss_minus) / (2 * epsilon)

    diff = (grad_analytic - grad_numeric).abs

    # puts "analytic=#{grad_analytic} numeric=#{grad_numeric.to_f} diff=#{diff.to_f}"
    expect(diff).to be < tolerance
  end
end
