require "ir_gradcheck"

# Backends::MLX::Compiled, IR functions lowered to MLX: against
# IR::Interpreter, the reference, bit for bit (but pow, log1p and normal
# draws: see IRGradCheck::MLX_INEXACT_OPS); random draws threaded through the
# backend's key; one_hot's check; Trace's use of it.
describe Maurograd::Backends do
  include IRGradCheck

  ir = Maurograd::IR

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

  let(:mlx) { Maurograd::Backends.fetch(:mlx) }

  # Host arrays of a function run both ways (seeded alike, for random
  # ops), and whether the lowered one has ops MLX computes inexactly.
  def both(function, arrays)
    natives = arrays.map { |a| mlx.from(a) }
    Maurograd.seed!(11)
    want = Maurograd::IR::Interpreter.run(function, natives, backend: mlx).map { |o| mlx.to_host(o) }
    Maurograd.seed!(11)
    lowered = mlx.compile(function)
    got = lowered.run(natives).map { |o| mlx.to_host(o) }
    [got, want, lowered.function.body.any? { |o| IRGradCheck::MLX_INEXACT_OPS.include?(o.op.name) }]
  end

  def compare(function, arrays)
    got, want, inexact = both(function, arrays)
    expect_matching(got, want, inexact: inexact)
  end

  with "every op, and its gradient function, lowered" do
    non_differentiable = [
      [:greater, [[[2, 3], :normal], [[3], :normal]], {}],
      [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4}],
      [:cast, [[[2, 3], :normal]], {dtype: :i32}],
      [:random_normal, [], {shape: [3, 2]}],
      [:random_uniform, [], {shape: [5]}],
      [:random_bernoulli, [], {shape: [4], p: 0.25}]
    ]
    (IRGradCheck.cases + non_differentiable).each_with_index do |(name, inputs, attrs, _dtype), i|
      next if attrs[:dtype] == :f64

      it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?}".squeeze(" ") do
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f32, (100 * i) + j) }
        f = ir_function(name, arrays, attrs)
        compare(f, arrays)
        next unless f.params.any? { |p| p.type.float? } && Maurograd::IR.registry.fetch(name).differentiable?

        grad = Maurograd::IR.vjp(f)
        cotangents = f.returns.each_with_index.map { |v, k| ir_input(v.shape, v.type.float? ? :normal : [:indices, 3], v.dtype, (100 * i) + 50 + k) }
        compare(grad, arrays + cotangents)
      end
    end
  end

  with "random ops" do
    let(:f) do
      ir::Builder.function(:draws, x: ir.f32(3)) do |b, x|
        [b.add(x, b.random_normal(shape: [3])), b.random_uniform(shape: [2, 2]), b.random_bernoulli(shape: [4], p: 0.5)]
      end
    end

    it "draws at every call what the interpreter draws, in order, advancing the backend's key alike" do
      x = mlx.from(host_array([1.0, 2.0, 3.0], [3]))
      Maurograd.seed!(3)
      want = Array.new(3) { Maurograd::IR::Interpreter.run(f, [x], backend: mlx).map { |o| mlx.to_host(o) } }
      key = mlx.to_host(mlx.random_key)
      Maurograd.seed!(3)
      lowered = mlx.compile(f)
      got = Array.new(3) { lowered.run([x]).map { |o| mlx.to_host(o) } }
      expect(got).to be == want
      expect(mlx.to_host(mlx.random_key)).to be == key
      expect(got.uniq.size).to be == 3
      expect(lowered.traces).to be == 1
    end

    it "draws eager's numbers bit for bit, normal ones included, which MLX computes otherwise when compiled" do
      g = ir::Builder.function(:g, x: ir.f32(256, 256)) do |b, x|
        [b.add(b.mul(x, b.random_normal(shape: [256, 256])), b.random_uniform(shape: [256, 256]))]
      end
      x = mlx.from(host_array(Array.new(256 * 256) { |i| (i % 7) - 3.0 }, [256, 256]))
      Maurograd.seed!(8)
      want = Array.new(2) { mlx.to_host(Maurograd::IR::Interpreter.run(g, [x], backend: mlx)[0]) }
      Maurograd.seed!(8)
      lowered = mlx.compile(g)
      expect(Array.new(2) { mlx.to_host(lowered.run([x])[0]) }).to be == want
    end

    it "makes the draws before running the compiled function, which itself draws nothing" do
      lowered = mlx.compile(f)
      x = mlx.from(host_array([1.0, 2.0, 3.0], [3]))
      Maurograd.seed!(1)
      lowered.run([x])
      compiled = lowered.instance_variable_get(:@compiled)
      draws = [mlx.ir_kernels.random_normal([3], :f32), mlx.ir_kernels.random_uniform([2, 2], :f32), mlx.ir_kernels.random_bernoulli([4], 0.5, :f32)]
      a = compiled.call([x] + draws).map { |o| mlx.to_host(o) }
      b = compiled.call([x] + draws).map { |o| mlx.to_host(o) }
      expect(a).to be == b
      expect(a[1]).to be == mlx.to_host(draws[1])
    end
  end

  with "one_hot" do
    let(:f) { ir::Builder.function(:f, i: ir.i32(3)) { |b, i| [b.one_hot(i, num_classes: 4, dtype: :f32)] } }
    let(:bad) { mlx.from(Maurograd::CPU.array([1, 4, -1], :i32)) }

    it "gives rows of zeros for classes out of range, unchecked" do
      expect(mlx.to_host(mlx.compile(f, check: false).run([bad])[0]).to_a).to be == [[0.0, 1.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4]
    end

    it "raises for classes out of range, with checks on, as eager mode does" do
      lowered = mlx.compile(f, check: true)
      good = mlx.from(Maurograd::CPU.array([1, 3, 0], :i32))
      expect(mlx.to_host(lowered.run([good])[0]).to_a).to be == [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]
      expect { lowered.run([bad]) }.to raise_exception(ArgumentError, message: be == "class index out of range for C=4")
      expect { mlx.one_hot(bad, 4) }.to raise_exception(ArgumentError, message: be == "class index out of range for C=4")
      expect(lowered.traces).to be == 1
    end
  end

  it "traces once, and runs later calls without Ruby" do
    f = ir::Builder.function(:f, x: ir.f32(2, 3)) { |b, x| [b.tanh(b.exp(x))] }
    lowered = mlx.compile(f)
    x = mlx.from(host_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]))
    3.times { lowered.run([x]) }
    expect(lowered.traces).to be == 1
    expect(lowered.inspect).to be =~ /traced 1/
  end

  it "is what traces on MLX run" do
    w = Maurograd::Tensor.new(host_array([1.0, 2.0], [2]), backend: :mlx)
    trace = Maurograd::Trace.capture(Maurograd::Tensor.new(host_array([3.0, 4.0], [2]), backend: :mlx), state: [w]) { |x| (x * w).exp }
    expect(trace.executor).to be_a(Maurograd::Backends::MLX::Compiled)
    expect(Maurograd::Trace.capture(Maurograd::Tensor.new(host_array([3.0], [1])), state: []) { |x| x.exp }.executor).to be_a(Maurograd::IR::Executor)
  end
end
