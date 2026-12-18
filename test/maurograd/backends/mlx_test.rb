require "maurograd"
require "cross_backend"

# The MLX backend: its own behaviour, and the cross-backend tests against
# the CPU backend (fixtures/cross_backend.rb). Skipped where the MLX backend
# can't be loaded.
describe "MLX backend" do
  def mlx_available?
    Maurograd::Backends.fetch(:mlx)
    true
  rescue LoadError
    false
  end

  # Skip every test here where the MLX backend can't be loaded (e.g. on
  # Linux, or without mlx-c). MAUROGRAD_REQUIRE_MLX=1 turns the skip into
  # failures, for CI jobs that are meant to test MLX: there, a backend that
  # fails to build or load must not pass as 18 skips. Done in `around`, not
  # `before`: sus runs `before` outside the catch(:skip) that wraps the test
  # body, so calling skip there escapes as an UncaughtThrowError.
  def around(&block)
    return super if ENV["MAUROGRAD_REQUIRE_MLX"] == "1" || mlx_available?

    @__assertions__.skip("MLX backend not available")
  end

  it "keeps tensors on MLX and converts back to Numo" do
    t = Maurograd::Tensor.new(Numo::SFloat[[1, 2], [3, 4]], backend: :mlx)
    expect(t.data).to be_a(Maurograd::MLX::Array)
    expect(t.device).to be == :mlx
    expect(numo(t.to_numo)).to be == Numo::SFloat[[1, 2], [3, 4]]
    expect(t.sum.item).to be == 10.0

    t.to(:cpu)
    expect(t.data).to be_a(Maurograd::CPU::Array)
    t.to(:mlx)
    expect(t.data).to be_a(Maurograd::MLX::Array)
  end

  it "copies a contiguous view from its own first element, not its parent's" do
    parent = Numo::SFloat.new(6, 3).seq
    view = parent[2...4, false]
    expect(view.contiguous?).to be == true
    expect(numo(Maurograd::Tensor.new(view, backend: :mlx).to_numo)).to be == Numo::SFloat[[6, 7, 8], [9, 10, 11]]
    ints = Numo::Int32.new(6).seq[3...6]
    mlx = Maurograd::Backends::MLX
    expect(mlx.to_host(mlx.from(ints)).to_a).to be == [3, 4, 5]
  end

  it "drops about a fraction p of the elements in Dropout" do
    Maurograd.seed!(8)
    x = Maurograd::Tensor.new(Numo::SFloat.ones(200, 100), backend: :mlx)
    y = Maurograd::Layers::Dropout.new(0.3).forward(x).to_numo
    expect((y.eq(0).count.to_f / y.size - 0.3).abs).to be < 0.02
    expect((y[y.ne(0)] - 1.0 / 0.7).abs.max).to be < 1e-5
  end

  it "draws random tensors on the MLX backend, reproducibly" do
    Maurograd.seed!(30)
    n = Maurograd.randn(20_000, backend: :mlx)
    u = Maurograd.rand(4, 5000, backend: :mlx)
    expect(n.backend.backend_name).to be == :mlx
    expect(u.shape).to be == [4, 5000]

    host = n.to_numo
    expect(host.mean.abs).to be < 0.03
    expect((host.stddev - 1).abs).to be < 0.03
    expect(u.to_numo.min).to be >= 0
    expect(u.to_numo.max).to be < 1

    Maurograd.seed!(30)
    expect(Maurograd.randn(20_000, backend: :mlx).to_numo).to be == host
    expect(Maurograd.randn_like(u).backend.backend_name).to be == :mlx
  end

  include_context CrossBackend, :mlx
end
