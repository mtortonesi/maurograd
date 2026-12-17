require "maurograd"
require "stringio"

describe "Maurograd.solve and Tensor#logdet" do
  # A well-conditioned random matrix: random entries plus n on the diagonal.
  def matrix(n, seed:)
    Maurograd.seed!(seed)
    Numo::DFloat.new(n, n).rand_norm + Numo::DFloat.eye(n) * n
  end

  def tensor(values, requires_grad: false)
    Maurograd::Tensor.new(Numo::SFloat.cast(values), requires_grad: requires_grad)
  end

  def with_captured_stderr
    saved = $stderr
    $stderr = StringIO.new
    yield
  ensure
    $stderr = saved
  end

  def doubles(x) = Numo::DFloat.cast(x.is_a?(Maurograd::Tensor) ? x.data : x)

  # Finite-difference gradient of the scalar f(x), in double precision.
  def numeric_grad(xd, h = 1e-5)
    grad = Numo::DFloat.zeros(*xd.shape)
    xd.size.times do |i|
      plus = xd.dup
      minus = xd.dup
      plus[i] += h
      minus[i] -= h
      grad[i] = (yield(plus) - yield(minus)) / (2 * h)
    end
    grad
  end

  it "solves A x = b for a vector or a matrix b" do
    a = matrix(4, seed: 1)
    b = Numo::DFloat.new(4, 3).rand_norm
    x = Maurograd.solve(tensor(a), tensor(b))
    expect(x.shape).to be == [4, 3]
    expect((a.dot(doubles(x)) - b).abs.max).to be < 1e-5

    v = tensor(a).solve(Numo::SFloat.cast(b[true, 0])) # native arrays keep their dtype
    expect(v.shape).to be == [4]
    expect((doubles(v) - doubles(x)[true, 0]).abs.max).to be < 1e-6
  end

  it "backpropagates solve to A and b (checked by finite differences)" do
    ad = matrix(3, seed: 2)
    bd = Numo::DFloat.new(3, 2).rand_norm
    w = Numo::DFloat.new(3, 2).rand_norm
    f = ->(a, b) { (Numo::Linalg.solve(a, b) * w).sum }

    a = tensor(ad, requires_grad: true)
    b = tensor(bd, requires_grad: true)
    (Maurograd.solve(a, b) * tensor(w)).sum.backward
    expect((doubles(a.grad) - numeric_grad(ad) { |v| f.call(v, bd) }).abs.max).to be < 1e-4
    expect((doubles(b.grad) - numeric_grad(bd) { |v| f.call(ad, v) }).abs.max).to be < 1e-4

    # And with a vector b.
    a = tensor(ad, requires_grad: true)
    bv = bd[true, 0]
    b = tensor(bv, requires_grad: true)
    (a.solve(b) * tensor(w[true, 0])).sum.backward
    g = ->(m, v) { (Numo::Linalg.solve(m, v) * w[true, 0]).sum }
    expect((doubles(a.grad) - numeric_grad(ad) { |v| g.call(v, bv) }).abs.max).to be < 1e-4
    expect((doubles(b.grad) - numeric_grad(bv) { |v| g.call(ad, v) }).abs.max).to be < 1e-4
  end

  it "computes log |det A|, -Infinity for a singular matrix" do
    a = matrix(5, seed: 3)
    expect((tensor(a).logdet.item - Math.log(Numo::Linalg.det(a).abs)).abs).to be < 1e-4
    flip = Numo::DFloat.eye(3)[[1, 0, 2], true] * 2 # det = -8
    expect((tensor(flip).logdet.item - Math.log(8)).abs).to be < 1e-6
    # (LAPACK's warning about the singular matrix is captured, not printed.)
    singular = with_captured_stderr { tensor([[1.0, 2.0], [2.0, 4.0]]).logdet.item }
    expect(singular).to be == -Float::INFINITY
  end

  it "backpropagates logdet as A^-T (checked by finite differences)" do
    ad = matrix(4, seed: 4)
    a = tensor(ad, requires_grad: true)
    (a.logdet * 3.0).backward
    numeric = numeric_grad(ad) { |v| 3 * Math.log(Numo::Linalg.det(v).abs) }
    expect((doubles(a.grad) - numeric).abs.max).to be < 1e-4
  end

  it "gives a Gaussian log-density with a full covariance, and its gradient" do
    # log N(x | 0, C) for C = L L^T + I, against the closed form.
    Maurograd.seed!(5)
    l = Numo::DFloat.new(3, 2).rand_norm
    x = Numo::DFloat.new(3).rand_norm
    c = l.dot(l.transpose) + Numo::DFloat.eye(3)
    expected = -0.5 * (3 * Math.log(2 * Math::PI) + Math.log(Numo::Linalg.det(c)) + x.dot(Numo::Linalg.solve(c, x)))

    lt = tensor(l, requires_grad: true)
    ct = lt.matmul(lt.transpose) + tensor(Numo::DFloat.eye(3))
    xt = tensor(x)
    log_p = (ct.logdet + (xt * ct.solve(xt)).sum + 3 * Math.log(2 * Math::PI)) * -0.5
    expect((log_p.item - expected).abs).to be < 1e-5

    log_p.backward
    numeric = numeric_grad(l) do |v|
      cv = v.dot(v.transpose) + Numo::DFloat.eye(3)
      -0.5 * (Math.log(Numo::Linalg.det(cv)) + x.dot(Numo::Linalg.solve(cv, x)))
    end
    expect((doubles(lt.grad) - numeric).abs.max).to be < 1e-4
  end

  it "checks shapes" do
    expect { Maurograd.solve(tensor(Numo::SFloat.zeros(2, 3)), tensor([1, 2])) }.to raise_exception(ArgumentError)
    expect { Maurograd.solve(tensor(Numo::SFloat.eye(2)), tensor([1, 2, 3])) }.to raise_exception(ArgumentError)
    expect { tensor(Numo::SFloat.zeros(2, 3)).logdet }.to raise_exception(ArgumentError)
  end
end
