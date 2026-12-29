require "ir_gradcheck"

# IR::Executor against IR::Interpreter, the reference: the same results,
# bit for bit; and the plan's own features: freeing values, pairing side
# data, decompositions, checks.
describe Maurograd::IR::Executor do
  include IRGradCheck

  ir = Maurograd::IR

  # Host arrays of a function run both ways (the generator seeded alike
  # for each, for random ops).
  both = lambda do |function, arrays, backend|
    bk = Maurograd::Backends.fetch(backend)
    natives = arrays.map { |a| bk.from(a) }
    Maurograd.seed!(11)
    want = ir::Interpreter.run(function, natives, backend: bk).map { |o| bk.to_host(o) }
    Maurograd.seed!(11)
    got = ir::Executor.new(function, backend: bk).run(natives).map { |o| bk.to_host(o) }
    [got, want]
  end

  with "every op, and its gradient function" do
    non_differentiable = [
      [:greater, [[[2, 3], :normal], [[3], :normal]], {}],
      [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4}],
      [:cast, [[[2, 3], :normal]], {dtype: :i32}],
      [:random_normal, [], {shape: [3, 2]}],
      [:random_bernoulli, [], {shape: [4], p: 0.25}]
    ]
    (IRGradCheck.cases + non_differentiable).each_with_index do |(name, inputs, attrs, dtype), i|
      [[:cpu, dtype || :f64], [:ruby, dtype || :f64], [:mlx, :f32]].each do |backend, dt|
        next if backend == :mlx && attrs[:dtype] == :f64

        it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend} (#{dt})".squeeze(" ") do
          skip_unless_backend(backend)
          arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
          f = ir_function(name, arrays, attrs)
          got, want = both.call(f, arrays, backend)
          expect(got).to be == want
          next unless f.params.any? { |p| p.type.float? } && Maurograd::IR.registry.fetch(name).differentiable?

          grad = Maurograd::IR.vjp(f)
          cotangents = f.returns.each_with_index.map { |v, k| ir_input(v.shape, v.type.float? ? :normal : [:indices, 3], v.dtype, (100 * i) + 50 + k) }
          got, want = both.call(grad, arrays + cotangents, backend)
          expect(got).to be == want
        end
      end
    end
  end

  with "the plan" do
    let(:f32) { ir.f32(2, 3) }

    it "runs kernels in order, frees each value after its last use, and keeps the returned ones" do
      f = ir::Builder.function(:f, x: f32, y: f32) do |b, x, y|
        e = b.exp(x)
        [b.add(e, y), e, x]
      end
      executor = ir::Executor.new(f, backend: :cpu, check: false)
      expect(executor.source).to be == <<~RUBY.chomp
        def execute(args)
          k = @kernels
          c = @constants
          v0 = args[0]
          v1 = args[1]
          v2 = k.exp(v0)
          v3 = k.add(v2, v1)
          v1 = nil
          [v3, v2, v0]
        end
      RUBY
      x = host_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
      got, want = both.call(f, [x, x], :cpu)
      expect(got).to be == want
    end

    it "calls ops whose results are unused, as random ones must be, and drops their results" do
      f = ir::Builder.function(:f) do |b|
        b.random_uniform(shape: [3])
        b.random_normal(shape: [2])
      end
      executor = ir::Executor.new(f, backend: :cpu, check: false)
      expect(executor.source).to be(:include?, "  k.random_uniform(c[0], :f32)\n  v1 = k.random_normal(c[1], :f32)\n")
      got, want = both.call(f, [], :cpu)
      expect(got).to be == want
    end

    it "takes variadic ops, ops with several results, functions without ops, and attributes that aren't literals" do
      f = ir::Builder.function(:f, x: f32, g: ir.f32(2, 3, 1, 1), gamma: ir.f32(3)) do |b, x, g, gamma|
        dx, dgamma, = b.batchnorm2d_grad(g, b.reshape(x, shape: [2, 3, 1, 1]), gamma, eps: 1e-3)
        [b.concat(x, x, axis: 0), dx, dgamma, b.add(x, b.constant(value: Float::INFINITY)), b.mul(x, b.constant(value: -0.0))]
      end
      executor = ir::Executor.new(f, backend: :cpu)
      expect(executor.source).to be(:include?, "k.concat([v0, v0], 0)")
      expect(executor.source).to be =~ /v\d+, v\d+, _ = k\.batchnorm2d_grad/
      expect(executor.source).to be(:include?, "k.constant(c[")
      arrays = [ir_input([2, 3], :normal, :f32, 1), ir_input([2, 3, 1, 1], :normal, :f32, 2), ir_input([3], :normal, :f32, 3)]
      got, want = both.call(f, arrays, :cpu)
      expect(got).to be == want
      expect(host_values(got.last).map { |v| 1.0 / v }.uniq.size).to be == 2 # signed zeros kept

      empty = ir::Builder.function(:id, x: f32) { |_b, x| [x, x] }
      x = arrays.first
      expect(ir::Executor.new(empty, backend: :cpu).call(x)).to be == [x, x]
    end

    it "decomposes the ops the backend has no kernel for, and refuses ops it can't run" do
      f = ir::Builder.function(:f, x: f32) { |b, x| b.log_softmax(x, axis: 1) }
      %i[cpu ruby].each do |backend|
        executor = ir::Executor.new(f, backend: backend)
        expect(executor.function.body.map(&:name)).not.to be(:include?, :log_softmax)
        got, want = both.call(f, [ir_input([2, 3], :normal, :f32, 4)], backend)
        expect(got).to be == want
      end

      registry = ir::Registry.new
      registry.define(:nothing) do
        operands :x
        infer { |x| x }
      end
      g = ir::Builder.new(registry: registry).then do |b|
        x = b.param(f32)
        b.finish(:g, b.emit(:nothing, x))
      end
      expect { ir::Executor.new(g, backend: :cpu) }.to raise_exception(NotImplementedError, message: be =~ /no kernel for nothing/)
    end

    it "checks arguments and results only when asked to" do
      f = ir::Builder.function(:f, x: f32) { |b, x| b.exp(x) }
      wrong = host_array([1.0, 2.0], [2])
      expect(ir::Executor.new(f, backend: :cpu, check: false).call(wrong).first.shape).to be == [2]
      checked = ir::Executor.new(f, backend: :cpu, check: true)
      expect { checked.call(wrong) }.to raise_exception(ArgumentError, message: be =~ /argument 0 should be f32\[2,3\]/)
      expect { checked.call }.to raise_exception(ArgumentError, message: be == "@f takes 1 arguments, got 0")

      liar = Module.new do
        extend self

        def ir_kernels = self
        def native?(x) = Maurograd::Backends::CPU.native?(x)
        def ir_dtype(x) = Maurograd::Backends::CPU.ir_dtype(x)
        def backend_name = :liar
        def exp(x) = Maurograd::Backends::CPU::Kernels.exp(Maurograd::Backends::CPU::Kernels.cast(x, :f64))
      end
      x = host_array([1.0] * 6, [2, 3])
      expect(ir::Executor.new(f, backend: liar, check: false).call(x).first.dtype).to be == :f64
      expect { ir::Executor.new(f, backend: liar, check: true).call(x) }.to raise_exception(
        Maurograd::IR::Error, message: be =~ /kernel liar.exp should be f32\[2,3\], got f64/
      )
    end
  end

  it "runs a kernel table's _unchecked kernels, unless it checks" do
    kernels = Maurograd::Backends::CPU::Kernels
    table = Module.new do
      extend self

      define_method(:one_hot_unchecked) { |*args| kernels.one_hot(*args) }
      define_method(:respond_to_missing?) { |name, include_all = false| kernels.respond_to?(name, include_all) }
      define_method(:method_missing) { |name, *args| kernels.public_send(name, *args) }
    end
    backend = Module.new do
      extend self

      define_method(:ir_kernels) { table }
      define_method(:backend_name) { :unchecked }
      define_method(:ir_dtype) { |x| x.dtype }
      define_method(:native?) { |x| Maurograd::Backends::CPU.native?(x) }
    end
    f = ir::Builder.function(:f, i: ir.i32(3)) { |b, i| [b.tanh(b.one_hot(i, num_classes: 4, dtype: :f32))] }
    i = Maurograd::CPU.array([1, 3, 0], :i32)
    want = ir::Interpreter.run(f, [i], backend: :cpu)
    {false => "k.one_hot_unchecked(", true => "k.one_hot("}.each do |check, call|
      executor = ir::Executor.new(f, backend: backend, check: check)
      expect(executor.source).to be(:include?, call)
      expect(executor.source).to be(:include?, "k.tanh(")
      expect(executor.run([i])).to be == want
    end
  end

  with "side data" do
    # A training step's forward and backward through conv2d, maxpool2d,
    # batchnorm2d and group_norm, as IR.vjp builds it.
    let(:function) do
      ir::Builder.function(:f, x: ir.f32(2, 3, 8, 8), w: ir.f32(4, 3, 3, 3), gamma: ir.f32(4), beta: ir.f32(4)) do |b, x, w, gamma, beta|
        y = b.conv2d(x, w, stride: 1, padding: 1)
        y = b.batchnorm2d(y, gamma, beta, eps: 1e-5)
        y = b.group_norm(y, gamma, beta, groups: 2, eps: 1e-5)
        b.maxpool2d(y, kernel: [2, 2], stride: 2)
      end
    end
    let(:arrays) do
      [ir_input([2, 3, 8, 8], :normal, :f32, 1), ir_input([4, 3, 3, 3], :normal, :f32, 2),
        ir_input([4], :positive, :f32, 3), ir_input([4], :normal, :f32, 4), ir_input([2, 4, 4, 4], :normal, :f32, 5)]
    end

    it "pairs each forward with its gradient where the kernel table has _saving and _using kernels" do
      grad = Maurograd::IR.vjp(function)
      {cpu: 4, ruby: 0, mlx: 3}.each do |backend, pairs|
        next unless backend != :mlx || IRKernelCheck.mlx?

        executor = ir::Executor.new(grad, backend: backend)
        expect(executor.paired).to be == pairs
        expect(executor.source.scan("_saving(").size).to be == pairs
        got, want = both.call(grad, arrays, backend)
        expect(got).to be == want
      end
      source = ir::Executor.new(grad, backend: :cpu).source
      # Side data is dropped after its gradient.
      expect(source).to be =~ /k\.conv2d_weight_grad_using\(s(\d+),.*\n(  .*\n)*?  .*\bs\1 = nil/
    end

    it "doesn't pair a gradient with a forward on another input or with other attributes" do
      types = {x: ir.f32(1, 1, 4, 4), z: ir.f32(1, 1, 4, 4), g: ir.f32(1, 1, 2, 2), h: ir.f32(1, 1, 3, 3)}
      f = ir::Builder.function(:f, **types) do |b, x, z, g, h|
        [b.maxpool2d(x, kernel: [2, 2], stride: 2),
          b.maxpool2d_grad(g, z, kernel: [2, 2], stride: 2), # another input
          b.maxpool2d_grad(h, x, kernel: [2, 2], stride: 1), # another stride
          b.maxpool2d_grad(g, x, kernel: [2, 2], stride: 2)] # paired
      end
      executor = ir::Executor.new(f, backend: :cpu)
      expect(executor.paired).to be == 1
      expect(executor.source.scan("maxpool2d_grad_using").size).to be == 1
      arrays = types.values.each_with_index.map { |t, j| ir_input(t.shape, :normal, :f32, 6 + j) }
      got, want = both.call(f, arrays, :cpu)
      expect(got).to be == want
    end

    it "pairs batchnorm2d with its gradient and its running statistics, which share its side data" do
      f = ir::Builder.function(:f, x: ir.f32(2, 3, 4, 4), gamma: ir.f32(3), beta: ir.f32(3), g: ir.f32(2, 3, 4, 4)) do |b, x, gamma, beta, g|
        [b.batchnorm2d(x, gamma, beta), *b.batchnorm2d_statistics(x), *b.batchnorm2d_grad(g, x, gamma)]
      end
      inputs = f.params.each_with_index.map { |p, j| ir_input(p.type.shape, :normal, :f32, 20 + j) }
      %i[cpu mlx].each do |backend|
        next unless backend != :mlx || IRKernelCheck.mlx?

        source = ir::Executor.new(f, backend: backend).source
        expect(%w[_saving _statistics_using _grad_using].map { |s| source.scan("batchnorm2d#{s}(").size }).to be == [1, 1, 1]
        got, want = both.call(f, inputs, backend)
        expect(got).to be == want
      end
    end

    it "falls back to the plain kernel where _using declines" do
      grad = Maurograd::IR.vjp(function)
      executor = ir::Executor.new(grad, backend: :cpu)
      kernels = Maurograd::Backends::CPU::Kernels
      declining = Module.new do
        extend self

        %i[conv2d_weight_grad maxpool2d_grad batchnorm2d_grad group_norm_grad].each do |name|
          define_method(:"#{name}_using") { |*| nil }
        end
        define_method(:respond_to_missing?) { |name, include_all = false| kernels.respond_to?(name, include_all) }
        define_method(:method_missing) { |name, *args| kernels.public_send(name, *args) }
      end
      executor.instance_variable_set(:@kernels, declining)
      natives = arrays.map { |a| Maurograd::Backends::CPU.from(a) }
      want = ir::Interpreter.run(grad, natives, backend: :cpu)
      expect(executor.run(natives)).to be == want
    end
  end
end
