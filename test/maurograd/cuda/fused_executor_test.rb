require "maurograd"
require "cuda_tests"
require "random_function"
require "tmpdir"

# Fusion on the GPU (CUDA::FusedExecutor, CUDA::Fusion): fused plans
# against plain ones, bit for bit (NaNs as NaN).
describe "Fusion on CUDA" do
  include CUDATests
  include RandomFunction

  def ir = Maurograd::IR

  def lib = Maurograd::CUDA

  def type(dtype, *shape) = ir::Type.new(shape: shape, dtype: dtype)

  def function(**params, &block) = ir::Builder.function(:f, **params, &block)

  def native(values, dtype, shape)
    cuda.from(Maurograd::CPU.from_binary(values.pack({f32: "f*", f64: "d*", i32: "l*"}.fetch(dtype)), dtype, shape))
  end

  def normal(dtype, shape, seed) = cuda.from(Maurograd::CPU::Generator.new(seed).normal(shape, dtype))

  # Runs the function fused and plain, and compares; the fused executor.
  # No group may be left unfused, unless said.
  def expect_same(f, arrays, declined: false, **options)
    want = ir::Executor.new(f, backend: cuda).run(arrays).map(&:to_host)
    fused = lib::FusedExecutor.new(f, **options)
    got = fused.run(arrays).map(&:to_host)
    expect(got.map { |y| [y.dtype, y.shape] }).to be == want.map { |y| [y.dtype, y.shape] }
    expect(got.map { |y| bits(y) }).to be == want.map { |y| bits(y) }
    expect(fused.runners.grep_v(lib::Fusion)).to be(:empty?) unless declined
    fused
  end

  it "computes random functions as the plain plan does, over special values" do
    groups = 0
    40.times do |seed|
      rng = Random.new(seed)
      dtype = seed.even? ? :f32 : :f64
      f = random_function(rng, dtype)
      arrays = f.params.map { |p| native(random_values(rng, p.type.size), dtype, p.shape) }
      groups += expect_same(f, arrays).partition.groups.size
    end
    expect(groups).to be > 40
  end

  # 70,000 elements to a sum take four passes of 32.
  it "reduces as the backend does, over every set of axes, in one pass and in several" do
    [[1], [7], [3, 1, 5], [3, 700], [700, 3], [2, 3, 4, 5], [5, 70_000], [30, 2, 300]].each_with_index do |shape, i|
      axes = (1..shape.size).flat_map { |n| (0...shape.size).to_a.combination(n).to_a }
      %i[f32 f64 i32].each do |dt|
        f = function(x: type(dt, *shape), row: type(dt, shape.last), t: type(dt, *shape.reverse)) do |bd, x, row, t|
          a = bd.add(x, bd.broadcast_to(row, shape: shape))
          b = bd.sub(a, bd.transpose(t, perm: (0...shape.size).to_a.reverse))
          reductions = axes.each_with_index.flat_map do |ax, j|
            [bd.reduce_sum(j.even? ? a : b, axes: ax, keepdims: j.odd?), bd.reduce_max(j.even? ? b : a, axes: ax, keepdims: j.even?)]
          end
          i.even? ? [*reductions, b] : reductions # with the reduced values written out too, or not
        end
        rng = Random.new(i)
        arrays = f.params.map do |p|
          native(Array.new(p.type.size) { (dt == :i32) ? rng.rand(-50_000..50_000) : (rng.rand - 0.5) * 10.0**rng.rand(-4..4) }, dt, p.shape)
        end
        fused = expect_same(f, arrays)
        expect(fused.partition.groups.sum { |g| g.members.count { |o| o.name.start_with?("reduce") } }).to be == 2 * axes.size
      end
    end
  end

  it "reads views, constants and exponents in place" do
    f = function(x: type(:f32, 4, 6), y: type(:f32, 5, 4), c: type(:f32)) do |bd, x, y, c|
      s = bd.slice(x, axis: 1, start: 1, stop: 6)
      t = bd.transpose(y, perm: [1, 0])
      a = bd.mul(bd.add(s, t), bd.constant(value: 0.1, dtype: :f32))
      b = bd.pow(bd.abs(a), exponent: 1.7)
      [bd.sub(b, bd.broadcast_to(c, shape: [4, 5])), bd.reduce_sum(bd.pow(a, exponent: 2), axes: [0], keepdims: false)]
    end
    fused = expect_same(f, [normal(:f32, [4, 6], 1), normal(:f32, [5, 4], 2), native([0.3], :f32, [])])
    expect(fused.partition.groups.map { |g| g.inputs.size }).to be == [3]
  end

  it "compiles one kernel for groups alike but for sizes and constants" do
    Dir.mktmpdir do |dir|
      compiler = lib::Compiler.new(cache_dir: dir)
      f = function(x: type(:f32, 6, 5), y: type(:f32, 7), z: type(:f32, 2, 3, 4)) do |bd, *xs|
        xs.each_with_index.map { |x, i| bd.tanh(bd.mul(x, bd.constant(value: i + 0.5, dtype: :f32))) }
      end
      arrays = f.params.map { |p| normal(:f32, p.shape, 3) }
      fused = expect_same(f, arrays, compiler: compiler)
      expect([fused.partition.groups.size, compiler.compiled]).to be == [3, 1]
      expect(fused.c_source.scan("__global__").size).to be == 1
      # Transposed, the input isn't stepped through as the output is.
      g = function(x: type(:f32, 6, 5)) { |bd, x| bd.tanh(bd.neg(bd.transpose(x, perm: [1, 0]))) }
      expect_same(g, arrays.first(1), compiler: compiler)
      expect(compiler.compiled).to be == 2
    end
  end

  it "compiles several sources at once, and raises for one that doesn't compile" do
    Dir.mktmpdir do |dir|
      compiler = lib::Compiler.new(cache_dir: dir)
      good = (1..3).map { |i| "extern \"C\" __global__ void f(int *p) { *p = #{i}; }" }
      libraries = compiler.compile_all([*good, good.first])
      expect(libraries.map(&:class).uniq).to be == [lib::Library]
      expect([libraries[3].equal?(libraries[0]), compiler.compiled]).to be == [true, 3]
      expect { compiler.compile_all(["int x = ;", "int y = ;"]) }.to raise_exception(lib::CompileError)
    end
  end

  it "runs a group unfused where its inputs come laid out otherwise" do
    f = function(x: type(:f32, 3, 3), y: type(:f32, 3, 3)) { |bd, x, y| bd.tanh(bd.mul(bd.exp(x), y)) }
    x, y = normal(:f32, [3, 3], 4), normal(:f32, [3, 3], 5)
    transposed = lib.transpose(x, [1, 0])
    runner = expect_same(f, [transposed, y]).runners.first
    expect([runner.accepts?([transposed, y]), runner.call([transposed, y])]).to be == [false, nil]
    expect([runner.accepts?([x, y]), runner.accepts?([x])]).to be == [true, false]
    expect(runner.accepts?([x, cuda.from(Maurograd::CPU.array([[1.0] * 3] * 3, :f64))])).to be == false
  end

  it "leaves groups with no elements, or too many arrays, unfused" do
    empty = function(x: type(:f32, 0, 4)) do |bd, x|
      y = bd.exp(bd.neg(x))
      [y, bd.reduce_sum(y, axes: [0], keepdims: false)]
    end
    expect_same(empty, [normal(:f32, [0, 4], 6)], declined: true)

    # Each input is stepped through in its own way: 100 sets of strides.
    shape = [2] * 8
    perms = (0...8).to_a.permutation.first(100)
    many = function(**perms.each_index.to_h { |i| [:"x#{i}", type(:f32, *shape)] }) do |bd, *xs|
      xs.zip(perms).map { |x, perm| bd.transpose(x, perm: perm) }.inject { |a, b| bd.add(a, b) }
    end
    fused = expect_same(many, perms.each_index.map { |i| normal(:f32, shape, i) }, declined: true)
    expect(fused.partition.groups.size).to be == 1
    expect(fused.runners.grep(lib::Fusion)).to be(:empty?)
  end

  it "checks the arguments and the values it writes" do
    f = function(x: type(:f32, 2, 3)) { |bd, x| bd.exp(bd.neg(x)) }
    fused = lib::FusedExecutor.new(f, check: true)
    expect { fused.run([normal(:f32, [3, 2], 7)]) }.to raise_exception(ArgumentError)
    expect(fused.run([normal(:f32, [2, 3], 7)]).first.shape).to be == [2, 3]
    expect(fused.inspect).to be =~ /on cuda: 2 ops, 2 in 1 kernels/
  end

  it "checks one_hot's class indices only when asked to, giving rows of zeros otherwise" do
    f = function(i: type(:i32, 3)) { |bd, i| [bd.one_hot(i, num_classes: 4, dtype: :f32)] }
    good, bad = native([1, 3, 0], :i32, [3]), native([1, 4, -1], :i32, [3])
    [lib::FusedExecutor, ir::Executor].each do |executor|
      unchecked = executor.new(f, backend: cuda, check: false)
      expect(unchecked.run([good])[0].to_a).to be == [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]
      expect(unchecked.run([bad])[0].to_a).to be == [[0.0, 1.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4]
      checked = executor.new(f, backend: cuda, check: true)
      expect(checked.run([good])[0].to_a).to be == unchecked.run([good])[0].to_a
      expect { checked.run([bad]) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
    end
  end

  it "is what compiled functions run, unless MAUROGRAD_FUSE=0" do
    f = function(x: type(:f32, 2, 3)) { |bd, x| bd.exp(bd.neg(x)) }
    old = ENV["MAUROGRAD_FUSE"]
    classes = [nil, "0"].map do |value|
      ENV["MAUROGRAD_FUSE"] = value
      cuda.compile(f).class
    end
    expect(classes).to be == [lib::FusedExecutor, ir::Executor]
  ensure
    ENV["MAUROGRAD_FUSE"] = old
  end

  it "refuses a launch that names an array it doesn't have, or takes too much" do
    f = function(x: type(:f32, 4)) { |bd, x| bd.exp(bd.neg(x)) }
    kernel = lib::FusedExecutor.new(f).partition.groups.first.kernel
    plan = lib::Fusion.plan(kernel)
    launch = plan.launches.first
    run = lib::Compiler.default.compile(launch.source).function(lib::Fusion::NAME, [], [], 0)
    make = ->(pointers, rest) { lib::Fusion.new(plan.inputs, plan.outputs, plan.temporaries, [[run, launch.threads, pointers, rest]]) }
    expect(make.call(launch.pointers, launch.rest)).to be_a(lib::Fusion)
    expect { make.call([[2, 0], [0, 0]], launch.rest) }.to raise_exception(ArgumentError, message: be =~ /no array 2/)
    expect { make.call(launch.pointers, "\0" * 4096) }.to raise_exception(ArgumentError, message: be =~ /at most 4096 bytes/)
  end
end
