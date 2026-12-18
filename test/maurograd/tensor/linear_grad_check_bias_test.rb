require "maurograd"

describe "Linear bias grad-check (multi out_features)" do
  it "matches numerical gradient for one bias element and keeps correct shape" do
    h = 1e-4
    tol = 1e-5

    x = Maurograd::Tensor.new(Numo::DFloat.new(5, 3).rand, requires_grad: true)
    w = Maurograd::Tensor.new(Numo::DFloat.new(7, 3).rand, requires_grad: true)  # Out=7
    b = Maurograd::Tensor.new(Numo::DFloat.new(7).rand, requires_grad: true)

    y = x.linear(w, b)
    loss = (y**2).sum
    loss.backward

    expect(b.grad.shape).to be == b.shape

    k = 4
    g_analytic = numo(b.grad)[k]

    orig = numo(b.data)[k]

    set_element(b, [k], orig + h)
    y1 = x.linear(w, b)
    l1 = (y1**2).sum.item

    set_element(b, [k], orig - h)
    y2 = x.linear(w, b)
    l2 = (y2**2).sum.item

    set_element(b, [k], orig)

    g_num = (l1 - l2) / (2.0 * h)
    diff = (g_analytic - g_num).abs
    expect(diff).to be < tol
  end
end
