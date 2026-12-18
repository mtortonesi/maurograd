require "maurograd"

describe "Linear grad-check (input element)" do
  it "matches numerical gradient for one input element" do
    h = 1e-4
    tol = 1e-5

    x = Maurograd::Tensor.new(Numo::DFloat.new(2, 3).rand, requires_grad: true)
    w = Maurograd::Tensor.new(Numo::DFloat.new(4, 3).rand, requires_grad: true)
    b = Maurograd::Tensor.new(Numo::DFloat.new(4).rand, requires_grad: true)

    y = x.linear(w, b)
    loss = (y**2).sum # sum(y^2)
    loss.backward

    i = 0
    j = 1
    g_analytic = numo(x.grad)[i, j]

    orig = numo(x.data)[i, j]

    set_element(x, [i, j], orig + h)
    y1 = x.linear(w, b)
    l1 = (y1**2).sum.item

    set_element(x, [i, j], orig - h)
    y2 = x.linear(w, b)
    l2 = (y2**2).sum.item

    set_element(x, [i, j], orig)

    g_num = (l1 - l2) / (2.0 * h)
    diff = (g_analytic - g_num).abs
    expect(diff).to be < tol
  end
end
