require "maurograd/tensor"
require "maurograd"

describe "Conv2D backward without bias" do
  it "does not crash and matches numerical gradient on one input and one weight element" do
    epsilon = 1e-3
    tolerance = 5e-2

    x = Maurograd::Tensor.new(Numo::DFloat.new(1, 2, 5, 5).rand - 0.5, requires_grad: true)
    w = Maurograd::Tensor.new(Numo::DFloat.new(3, 2, 3, 3).rand - 0.5, requires_grad: true)

    recompute = -> { (x.conv2d(w)**2).sum }

    loss = recompute.call
    loss.backward

    expect(x.grad).not.to be == nil
    expect(w.grad).not.to be == nil

    xi = [0, 1, 2, 2]
    grad_analytic_x = numo(x.grad)[*xi]
    orig_x = numo(x.data)[*xi]
    set_element(x, [*xi], orig_x + epsilon)
    loss_plus = recompute.call.item
    set_element(x, [*xi], orig_x - epsilon)
    loss_minus = recompute.call.item
    set_element(x, [*xi], orig_x)
    grad_numeric_x = (loss_plus - loss_minus) / (2 * epsilon)
    expect((grad_analytic_x - grad_numeric_x).abs).to be < tolerance

    wi = [1, 0, 1, 1]
    grad_analytic_w = numo(w.grad)[*wi]
    orig_w = numo(w.data)[*wi]
    set_element(w, [*wi], orig_w + epsilon)
    loss_plus = recompute.call.item
    set_element(w, [*wi], orig_w - epsilon)
    loss_minus = recompute.call.item
    set_element(w, [*wi], orig_w)
    grad_numeric_w = (loss_plus - loss_minus) / (2 * epsilon)
    expect((grad_analytic_w - grad_numeric_w).abs).to be < tolerance
  end
end
