require "maurograd"

# Maurograd::MLX.compile: a Ruby block compiled by MLX (MLX::Function).
describe "Maurograd::MLX.compile" do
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
  let(:mlx) { backend && Maurograd::MLX }

  def array(values, dtype = :f32) = backend.from(Maurograd::CPU.array(values, dtype))

  def bits(x) = backend.to_host(x).to_binary

  def values(x) = backend.to_host(x).to_a

  # A chain of elementwise ops, which MLX fuses when compiled.
  def chain(x, w)
    y = x
    20.times { y = mlx.tanh((y * w) + w) }
    [mlx.exp(y) - x, y * x]
  end

  it "runs the block's computation, calling the block once for the same input types" do
    calls = 0
    f = mlx.compile do |a, b|
      calls += 1
      [(a * b) + a, a - b]
    end
    expect(f).to be_a(Maurograd::MLX::Function)
    a = array([1.0, 2.0, 3.0])
    b = array([4.0, 5.0, 6.0])
    3.times do
      sum, difference = f.call([a, b])
      expect(values(sum)).to be == [5.0, 12.0, 21.0]
      expect(values(difference)).to be == [-3.0, -3.0, -3.0]
    end
    expect(f.call([b, a]).map { values(_1) }).to be == [[8.0, 15.0, 24.0], [3.0, 3.0, 3.0]]
    expect(calls).to be == 1
  end

  it "gives the uncompiled results bit for bit, fused" do
    Maurograd.seed!(1)
    x = Maurograd.randn([16, 16], backend: :mlx).data
    w = Maurograd.randn([16, 16], backend: :mlx).data
    f = mlx.compile { |a, b| chain(a, b) }
    expect(f.call([x, w]).map { bits(_1) }).to be == chain(x, w).map { bits(_1) }
  end

  it "traces again for inputs of new shapes or dtypes, and keeps the old traces" do
    calls = 0
    f = mlx.compile do |a|
      calls += 1
      [a * 2]
    end
    expect(values(f.call([array([1.0, 2.0])])[0])).to be == [2.0, 4.0]
    expect(values(f.call([array([1.0, 2.0, 3.0])])[0])).to be == [2.0, 4.0, 6.0]
    expect(calls).to be == 2
    expect(values(f.call([array([1, 2], :i32)])[0])).to be == [2, 4]
    expect(calls).to be == 3
    f.call([array([5.0, 6.0])])
    expect(calls).to be == 3
  end

  it "keeps each function's computation apart from others freed before it" do
    a = array([1.0, 2.0])
    200.times do |i|
      mlx.compile { |x| [x + i.to_f] }.call([a])
      GC.start if (i % 50).zero?
    end
    GC.start
    f = mlx.compile { |x| [x * 10.0] }
    expect(values(f.call([a])[0])).to be == [10.0, 20.0]
  end

  it "raises the block's exceptions, and traces again on the next call" do
    fail_once = true
    f = mlx.compile do |a|
      if fail_once
        fail_once = false
        raise ArgumentError, "from the block"
      end
      [a + 1.0]
    end
    expect { f.call([array([1.0])]) }.to raise_exception(ArgumentError, message: be == "from the block")
    expect(values(f.call([array([1.0])])[0])).to be == [2.0]
  end

  it "raises when the block reads values, which are placeholders while MLX traces" do
    f = mlx.compile { |a| [a * backend.to_host(a).to_a.sum] }
    expect { f.call([array([1.0, 2.0])]) }.to raise_exception(Maurograd::MLX::Error, message: be =~ /eval/)
  end

  it "refuses blocks that don't return an Array of MLX arrays, and arguments that aren't MLX arrays" do
    expect { mlx.compile { |a| a }.call([array([1.0])]) }.to raise_exception(TypeError)
    expect { mlx.compile { |_a| [1.0] }.call([array([1.0])]) }.to raise_exception(TypeError)
    f = mlx.compile { |a| [a] }
    expect { f.call([Maurograd::CPU.array([1.0], :f32)]) }.to raise_exception(TypeError)
    expect { f.call([nil]) }.to raise_exception(TypeError)
    expect { mlx.compile }.to raise_exception(ArgumentError)
  end

  it "draws the same numbers at every call from MLX's global random key" do
    # Why compiled functions need explicit keys: MLX bakes the global key
    # into the compiled graph.
    f = mlx.compile { |a| [a + mlx.normal([4])] }
    zeros = array([0.0, 0.0, 0.0, 0.0])
    expect(bits(f.call([zeros])[0])).to be == bits(f.call([zeros])[0])
  end
end
