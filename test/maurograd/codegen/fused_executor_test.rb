require "ir_gradcheck"
require "tmpdir"
require "stringio"

# Fusion on the CPU (Codegen::Partitioner, Codegen::FusedExecutor,
# Backends::CPU.compile): the groups and their schedule, and fused plans
# against IR::Executor's plain ones, bit for bit (NaNs as NaN).
describe Maurograd::Codegen::FusedExecutor do
  include IRGradCheck

  def ir = Maurograd::IR

  def cpu = Maurograd::Backends::CPU

  def f32(*shape) = ir.f32(*shape)

  def function(**params, &block) = ir::Builder.function(:f, **params, &block)

  def partition(f) = Maurograd::Codegen::Partitioner.new(f)

  # The bits of a CPU array's elements, NaNs as one NaN (compilers keep
  # neither their sign nor their payload).
  def bits(x)
    case x.dtype
    when :f32 then x.to_binary.unpack("L<*").map { |u| ((u & 0x7f800000) == 0x7f800000 && (u & 0x7fffff) != 0) ? :nan : u }
    when :f64 then x.to_binary.unpack("Q<*").map { |u| ((u >> 52) & 0x7ff == 0x7ff && (u & 0xfffffffffffff) != 0) ? :nan : u }
    else x.to_binary.unpack("l<*")
    end
  end

  # The function run fused and plain, the generator seeded alike.
  def both(f, arrays, check: true)
    natives = arrays.map { |a| cpu.from(a) }
    Maurograd.seed!(5)
    want = ir::Executor.new(f, backend: cpu, check: check).run(natives)
    Maurograd.seed!(5)
    fused = subject.new(f, backend: cpu, check: check)
    got = fused.run(natives)
    [got, want, fused]
  end

  def expect_same(f, arrays, **options)
    got, want, fused = both(f, arrays, **options)
    expect(got.size).to be == want.size
    got.zip(want).each_with_index do |(g, w), i|
      expect([i, g.dtype, g.shape]).to be == [i, w.dtype, w.shape]
      expect([i, bits(g)]).to be == [i, bits(w)]
    end
    fused
  end

  def names(group) = group.members.map(&:name)

  with "the partition" do
    it "fuses a chain into one kernel, its broadcast operand and constants inside" do
      f = function(x: f32(4, 3), b: f32(3)) do |bd, x, b|
        y = bd.add(bd.mul(x, bd.constant(value: 0.5)), bd.broadcast_to(b, shape: [4, 3]))
        bd.tanh(bd.exp(y))
      end
      p = partition(f)
      expect(p.groups.size).to be == 1
      group = p.groups.first
      expect(names(group)).to be == %i[mul add exp tanh]
      expect(group.absorbed.map(&:name)).to be == %i[constant broadcast_to]
      expect(group.inputs).to be == f.params
      expect(group.outputs).to be == f.returns
      expect(p.steps).to be == [group]
      expect(group.kernel.to_s).to be =~ /literal 0\.5/
      expect(group.kernel.to_s).to be =~ /broadcast_to\(%\d+, shape: \[4, 3\]\) : f32\[4, 3\] @0\+\[0, 1\]/
      expect(group.to_s).to be == "fused kernel k0 [4x3] (mul, add, exp, tanh)"
      expect_same(f, [ir_input([4, 3], :normal, :f32, 1), ir_input([3], :normal, :f32, 2)])
    end

    it "writes out the values read outside the group or returned, and no others" do
      f = function(x: f32(5)) do |bd, x|
        a = bd.exp(x)
        b = bd.neg(a)
        c = bd.mul(b, b)
        [bd.reduce_sum(b, axes: [0]), c]
      end
      group = partition(f).groups.first
      expect(names(group)).to be == %i[exp neg mul]
      expect(group.outputs.map(&:id)).to be == [f.body[1].results.first.id, f.returns.last.id]
      expect_same(f, [ir_input([5], :normal, :f32, 3)])
    end

    it "merges the groups an op joins, and splits them where a path leaves and comes back (a softmax)" do
      f = function(x: f32(2, 3), y: f32(2, 3)) do |bd, x, y|
        a = bd.exp(bd.neg(x))
        b = bd.log(bd.abs(y))
        c = bd.add(a, b)
        s = bd.reduce_sum(c, axes: [1], keepdims: true)
        bd.mul(bd.div(c, s), bd.constant(value: 2.0))
      end
      p = partition(f)
      expect(p.groups.map { |g| names(g) }).to be == [%i[neg exp abs log add], %i[div mul]]
      expect(p.steps.map { |s| s.is_a?(ir::Operation) ? s.name : :group }).to be == %i[group reduce_sum group]
      expect_same(f, [ir_input([2, 3], :normal, :f32, 4), ir_input([2, 3], :normal, :f32, 5)])
    end

    it "doesn't merge groups one of which reads the other through an op outside them" do
      f = function(x: f32(3, 3), y: f32(3, 3)) do |bd, x, y|
        a = bd.exp(bd.neg(x))
        s = bd.reduce_sum(a, axes: [0], keepdims: true)
        b = bd.mul(bd.tanh(y), s)
        bd.add(a, b)
      end
      p = partition(f)
      groups = p.groups.map { |g| names(g) }
      expect(groups).to be == [%i[neg exp], %i[tanh mul add]]
      expect_same(f, [ir_input([3, 3], :normal, :f32, 6), ir_input([3, 3], :normal, :f32, 7)])
    end

    it "keeps ops of other shapes, single ops and non-elementwise ops out" do
      f = function(x: f32(4, 3), b: f32(3)) do |bd, x, b|
        c = bd.exp(b) # [3]: a group of one
        y = bd.add(x, c)
        z = bd.matmul(bd.transpose(y, perm: [1, 0]), y)
        bd.relu(z)
      end
      p = partition(f)
      expect(p.groups).to be(:empty?)
      expect(p.steps).to be == f.body
      expect_same(f, [ir_input([4, 3], :normal, :f32, 8), ir_input([3], :normal, :f32, 9)])
    end

    it "reads transposed, sliced and reshaped views in place, but takes in a reshape the backend copies" do
      f = function(x: f32(3, 4), y: f32(4, 6), q: f32(4, 4)) do |bd, x, y, q|
        t = bd.transpose(x, perm: [1, 0])                  # [4, 3], strides [1, 4]
        s = bd.slice(y, axis: 1, start: 1, stop: 4)        # [4, 3], strides [6, 1], offset 1
        r = bd.reshape(bd.reshape(x, shape: [12]), shape: [4, 3]) # contiguous: a view
        copied = bd.reshape(bd.transpose(x, perm: [1, 0]), shape: [3, 4]) # not contiguous: copied
        u = bd.mul(bd.add(t, s), r)
        square = bd.reshape(bd.transpose(q, perm: [1, 0]), shape: [16]) # copied too
        [bd.exp(u), bd.log1p(bd.abs(bd.sub(copied, x))), bd.tanh(bd.neg(square))]
      end
      p = partition(f)
      expect(p.groups.size).to be == 3
      first, second, third = p.groups
      expect(first.absorbed.map(&:name)).to be == %i[transpose slice reshape reshape]
      expect(first.inputs).to be == f.params.first(2)
      expect(second.inputs.map(&:shape)).to be == [[3, 4], [3, 4]]
      expect([third.inputs.map(&:shape), third.absorbed]).to be == [[[16]], []]
      kept = p.steps.grep(ir::Operation).map(&:name)
      expect(kept).to be == %i[transpose reshape transpose reshape]
      expect_same(f, [ir_input([3, 4], :normal, :f32, 10), ir_input([4, 6], :normal, :f32, 11), ir_input([4, 4], :normal, :f32, 14)])
    end

    it "runs a group after an op between its members that reads it, and keeps random draws in order" do
      f = function(x: f32(4)) do |bd, x|
        a = bd.exp(x)
        s = bd.reduce_sum(a, axes: [0])
        r1 = bd.random_normal(shape: [4])
        b = bd.tanh(bd.mul(a, r1))
        r2 = bd.random_uniform(shape: [4])
        [s, bd.add(b, r2), bd.random_normal(shape: [4])]
      end
      p = partition(f)
      order = p.steps.map { |s| s.is_a?(ir::Operation) ? s.name : :group }
      expect(order).to be == %i[random_normal random_uniform group reduce_sum random_normal]
      expect_same(f, [ir_input([4], :normal, :f32, 12)])
    end
  end

  with "fused plans" do
    it "compute every op and its gradient function as the plain plan does" do
      cases = IRGradCheck.cases.select { |_, _, attrs, dtype| dtype.nil? || dtype == :f32 }
      fused = 0
      cases.each_with_index do |(name, inputs, attrs), i|
        %i[f32 f64].each do |dt|
          arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
          f = ir_function(name, arrays, attrs)
          fused += expect_same(f, arrays).partition.groups.size
          next unless f.params.any? { |p| p.type.float? } && ir.registry.fetch(name).differentiable?

          grad = ir.vjp(f)
          cotangents = f.returns.each_with_index.map { |v, k| ir_input(v.shape, :normal, v.dtype, (100 * i) + 50 + k) }
          fused += expect_same(grad, arrays + cotangents).partition.groups.size
        end
      end
      expect(fused).to be > 100
    end

    it "compute random functions as the plain plan does, over special values" do
      special = [0.0, -0.0, 1.0, -1.0, Float::NAN, Float::INFINITY, -Float::INFINITY, 1e-40, 3e38, 88.7, -104.0]
      groups = 0
      40.times do |seed|
        rng = Random.new(seed)
        dtype = seed.even? ? :f32 : :f64
        f = random_function(rng, dtype)
        arrays = f.params.map do |p|
          values = Array.new(p.type.size) { (rng.rand(4) == 0) ? special.sample(random: rng) : rng.rand(-3.0..3.0) }
          host_array(values, p.shape, dtype)
        end
        groups += expect_same(f, arrays, check: false).partition.groups.size
      end
      expect(groups).to be > 40
    end

    it "run a group unfused where its inputs come laid out otherwise" do
      f = function(x: f32(3, 3), y: f32(3, 3)) { |bd, x, y| bd.tanh(bd.mul(bd.exp(x), y)) }
      x = cpu.from(ir_input([3, 3], :normal, :f32, 13))
      transposed = Maurograd::CPU.transpose(x, [1, 0])
      fused = subject.new(f, backend: cpu)
      runner = fused.runners.first
      expect(runner.call([transposed, x])).to be_nil
      got, = fused.run([transposed, x])
      want, = ir::Executor.new(f, backend: cpu).run([transposed, x])
      expect(bits(got)).to be == bits(want)
      expect(runner.call([x, x])).not.to be_nil
    end

    it "check the arguments and the values they write" do
      f = function(x: f32(2, 3)) { |bd, x| bd.exp(bd.neg(x)) }
      fused = subject.new(f, backend: cpu, check: true)
      expect { fused.run([Maurograd::CPU.array([1.0, 2.0], :f32)]) }.to raise_exception(ArgumentError)
      expect(fused.source).to be =~ /chk\(v\d+, 0, 0\)/
      expect(fused.source).to be =~ /@runners\[0\]\.call\(a\) \|\| g0\(a\)/
      expect(fused.c_source).to be =~ /void mg_k_k0\(/
      expect(fused.inspect).to be =~ /2 in 1 kernels/
    end

    it "compile no library for a function with nothing to fuse" do
      f = function(x: f32(2, 3)) { |bd, x| bd.exp(x) }
      compiler = Maurograd::Codegen::CCompiler.new(command: "/nonexistent/cc", cache_dir: Dir.tmpdir)
      fused = subject.new(f, backend: cpu, compiler: compiler)
      expect(fused.runners).to be(:empty?)
    end
  end

  with "Backends::CPU.compile" do
    let(:f) { function(x: f32(2, 3)) { |bd, x| bd.exp(bd.neg(x)) } }

    def with_env(name, value)
      old = ENV[name]
      ENV[name] = value
      yield
    ensure
      ENV[name] = old
    end

    it "fuses, unless MAUROGRAD_FUSE=0" do
      with_env("MAUROGRAD_FUSE", nil) { expect(cpu.compile(f)).to be_a(subject) }
      with_env("MAUROGRAD_FUSE", "0") do
        expect(cpu.fuse?).to be == false
        expect(cpu.compile(f).class).to be == ir::Executor
      end
    end

    it "runs plans unfused without a compiler, saying so once" do
      cpu.instance_variable_set(:@compile_warned, nil)
      Dir.mktmpdir do |dir|
        compiler = Maurograd::Codegen::CCompiler.new(command: "/nonexistent/cc", cache_dir: dir)
        stderr = $stderr
        $stderr = StringIO.new
        begin
          plans = with_env("MAUROGRAD_FUSE", nil) { 2.times.map { cpu.compile(f, compiler: compiler) } }
          messages = $stderr.string.lines
        ensure
          $stderr = stderr
        end
        expect(plans.map(&:class)).to be == [ir::Executor, ir::Executor]
        expect(messages.size).to be == 1
        expect(messages.first).to be =~ /run unfused on the CPU: no C compiler/
      end
    ensure
      cpu.instance_variable_set(:@compile_warned, nil)
    end

    it "is what compiled functions run on the CPU" do
      skip "not on the CPU backend" unless Maurograd.backend == cpu
      plans = []
      spy = Module.new { define_method(:compile) { |function, **options| super(function, **options).tap { |p| plans << p } } }
      cpu.singleton_class.prepend(spy)
      g = Maurograd.compile { |x| (x * 2.0 + 1.0).tanh }
      x = Maurograd::Tensor.new([[0.5, -1.0, 2.0]])
      with_env("MAUROGRAD_FUSE", nil) { expect(g.call(x).data.to_a).to be == (x * 2.0 + 1.0).tanh.data.to_a }
      expect(plans.map(&:class)).to be == [subject]
      expect(plans.first.partition.groups.size).to be == 1
    ensure
      spy&.send(:remove_method, :compile)
    end
  end

  # A random function of elementwise ops over [4, 4] (and [4], [] and
  # [1, 4] values), with reductions, views and constants among them.
  def random_function(rng, dtype)
    type = ->(*shape) { ir::Type.new(shape: shape, dtype: dtype) }
    unary = %i[neg abs exp log log1p sqrt tanh logistic relu]
    binary = %i[add sub mul div maximum minimum greater greater_equal relu_grad tanh_grad logistic_grad]
    ir::Builder.function(:random, x: type.call(4, 4), y: type.call(4, 4), b: type.call(4)) do |bd, x, y, b|
      pool = [x, y, b]
      pick = ->(shape = nil) { (shape ? pool.select { |v| v.shape == shape } : pool).sample(random: rng) }
      14.times do
        v = case rng.rand(10)
        when 0, 1, 2 then (rng.rand(5) == 0) ? bd.pow(pick.call, exponent: [2, 0.5, 3, -1].sample(random: rng)) : bd.emit(unary.sample(random: rng), pick.call)
        when 3, 4, 5
          op = binary.sample(random: rng)
          a = pick.call
          bd.emit(op, a, op.end_with?("_grad") ? pick.call(a.shape) : pick.call)
        when 6 then bd.emit(binary.first(8).sample(random: rng), pick.call, bd.constant(value: rng.rand(-2.0..2.0).round(2), dtype: dtype))
        when 7 then bd.reduce_sum(pick.call([4, 4]), axes: [rng.rand(2)], keepdims: rng.rand(2) == 0)
        when 8 then (rng.rand(2) == 0) ? bd.transpose(pick.call([4, 4]), perm: [1, 0]) : bd.reshape(bd.reshape(pick.call([4, 4]), shape: [16]), shape: [4, 4])
        else bd.broadcast_to(pick.call([4]), shape: [4, 4])
        end
        pool << v
      end
      [pool.last, pool[-4], pool[-8]].uniq
    end
  end
end
