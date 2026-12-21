require "maurograd"

# The MLX backend's random key: Maurograd.seed! sets it, every draw splits
# it (Backends::MLX.random_key).
describe "MLX backend random key" do
  def mlx_available?
    Maurograd::Backends.fetch(:mlx)
    true
  rescue LoadError
    false
  end

  # As in mlx_test.rb: skipped without MLX, unless MAUROGRAD_REQUIRE_MLX=1.
  def around(&block)
    return super if ENV["MAUROGRAD_REQUIRE_MLX"] == "1" || mlx_available?

    @__assertions__.skip("MLX backend not available")
  end

  let(:backend) { Maurograd::Backends.fetch(:mlx) }
  let(:lib) { backend && Maurograd::MLX }

  def bits(x) = backend.to_host(x).to_binary

  # Float32 values from bits, and the largest distance between two lists
  # of them, in ulps.
  def floats(b) = b.unpack("e*")
  def ulps(a, b) = floats(a).zip(floats(b)).map { |x, y| ([x].pack("e").unpack1("l<") - [y].pack("e").unpack1("l<")).abs }.max

  # One draw of each kind, through the kernels and the backend's methods.
  def draws
    k = backend.ir_kernels
    [k.random_normal([3, 4], :f32), k.random_uniform([5], :f32), k.random_bernoulli([6], 0.3, :f32),
      backend.normal([2]), backend.uniform([2]), backend.bernoulli([7], 0.6)].map { bits(_1) }
  end

  it "draws the same numbers after the same seed, and new ones otherwise" do
    backend
    Maurograd.seed!(11)
    first = draws
    second = draws
    Maurograd.seed!(11)
    expect(draws).to be == first
    expect(draws).to be == second
    expect(first.zip(second).count { |a, b| a == b }).to be == 0
    Maurograd.seed!(12)
    expect(draws.zip(first).count { |a, b| a == b }).to be == 0
  end

  it "splits the key once per draw: the draw takes the second half, the key becomes the first" do
    Maurograd.seed!(5)
    expect(bits(backend.random_key)).to be == bits(lib.random_key(5))
    drawn = backend.ir_kernels.random_normal([8], :f32)

    key, sub = lib.random_split(lib.random_key(5))
    expect(bits(drawn)).to be == bits(lib.normal([8], sub))
    expect(bits(backend.random_key)).to be == bits(key)
  end

  it "starts from the last seed when first used after Maurograd.seed!" do
    Maurograd.seed!(4)
    expected = draws
    Maurograd.seed!(4)
    backend.instance_variable_set(:@random_key, nil) # as if loaded after seeding
    expect(Maurograd.initial_seed).to be == 4
    expect(draws).to be == expected
  end

  it "draws again what it drew from a key set back" do
    Maurograd.seed!(2)
    backend.normal([4])
    saved = backend.random_key
    a = draws
    backend.random_key = saved
    expect(draws).to be == a
    expect { backend.random_key = Maurograd::CPU.array([1, 2], :i32) }.to raise_exception(TypeError)
  end

  it "gives each draw its values whatever order they are computed in" do
    Maurograd.seed!(3)
    expected = draws
    Maurograd.seed!(3)
    k = backend.ir_kernels
    lazy = [k.random_normal([3, 4], :f32), k.random_uniform([5], :f32), k.random_bernoulli([6], 0.3, :f32),
      backend.normal([2]), backend.uniform([2]), backend.bernoulli([7], 0.6)]
    expect(lazy.reverse.map { bits(_1) }.reverse).to be == expected
  end

  it "draws Maurograd.randn and Dropout masks from the key" do
    Maurograd.seed!(9)
    x = Maurograd::Tensor.new(Maurograd::CPU.array(Array.new(100, 1.0), :f32), backend: :mlx)
    a = [Maurograd.randn([10], backend: :mlx), Maurograd::Layers::Dropout.new(0.5).forward(x)].map { bits(_1.data) }
    Maurograd.seed!(9)
    b = [Maurograd.randn([10], backend: :mlx), Maurograd::Layers::Dropout.new(0.5).forward(x)].map { bits(_1.data) }
    expect(b).to be == a
  end

  it "lets a compiled function draw new numbers at every call, eager's, with the key as input and output" do
    calls = 0
    f = lib.compile do |key, x|
      calls += 1
      key, sub = lib.random_split(key)
      [key, x + lib.normal([4], sub)]
    end
    zeros = backend.zeros([4])

    Maurograd.seed!(21)
    eager = Array.new(3) { bits(backend.normal([4]) + zeros) }

    Maurograd.seed!(21)
    compiled = Array.new(3) do
      backend.random_key, y = f.call([backend.random_key, zeros])
      bits(y)
    end
    # The same draws, within the ulps a compiled random_normal may be off
    # (see IRGradCheck::MLX_INEXACT_OPS), but new ones at every call.
    expect(compiled.zip(eager).map { |c, e| ulps(c, e) }.max).to be <= 4
    expect(compiled.uniq.size).to be == 3
    expect(calls).to be == 1
  end
end
