require "maurograd"
require "tmpdir"
require "cuda_tests"

# The CUDA backend's kernels against the CPU backend's: the same bits,
# but for the math functions, which come from other libraries.
describe "Maurograd::CUDA kernels" do
  include CUDATests

  def lib = Maurograd::CUDA

  def kernels = cuda::Kernels

  # Ops computed by a math library, on the CPU by libm: within a few ulps.
  math = %i[exp log log1p sin cos tanh logistic]
  special = [0.0, -0.0, 1.0, -1.0, Float::NAN, Float::INFINITY, -Float::INFINITY, 1e-40, 3e38, 88.7, -104.0]

  # Host values with special ones among them.
  define_method(:values) do |shape, dtype, seed|
    rng = Random.new(seed)
    list = Array.new(shape.reduce(1, :*)) do
      next rng.rand(-9..9) if dtype == :i32

      (rng.rand(4) == 0) ? special.sample(random: rng) : rng.rand(-3.0..3.0)
    end
    host_array(list, shape, dtype)
  end

  # The same view of a [4, 6, 5] array on either backend.
  layouts = {
    contiguous: ->(l, x) { x },
    transposed: ->(l, x) { l.transpose(x, [2, 0, 1]) },
    sliced: ->(l, x) { l.slice(x, 1, 1, 5) },
    broadcast: ->(l, x) { l.broadcast_to(l.slice(x, 1, 2, 3), [3, 4, 6, 5]) },
    scalar: ->(l, x) { l.reshape(l.slice(l.slice(l.slice(x, 0, 1, 2), 1, 1, 2), 2, 1, 2), []) },
    empty: ->(l, x) { l.slice(x, 0, 2, 2) }
  }

  define_method(:expect_same) do |op, got, want|
    got = got.to_host
    expect([op, got.dtype, got.shape]).to be == [op, want.dtype, want.shape]
    if math.include?(op) then expect(ulps(got, want)).to be <= 4
    else expect([op, bits(got)]).to be == [op, bits(want)]
    end
  end

  with "elementwise ops" do
    %i[f32 f64 i32].each do |dtype|
      ops = Maurograd::Codegen::Kernel::UNARY - %i[pow cast]
      ops -= Maurograd::Codegen::Kernel::FLOAT_ONLY if dtype == :i32
      ops.each do |op|
        it "computes #{op} in #{dtype} in every layout" do
          x = values([4, 6, 5], dtype, 1)
          layouts.each_value do |view|
            expect_same(op, kernels.public_send(op, view.call(lib, cuda.from(x))), cpu::Kernels.public_send(op, view.call(Maurograd::CPU, x)))
          end
        end
      end

      ops = Maurograd::Codegen::Kernel::BINARY
      ops -= Maurograd::Codegen::Kernel::FLOAT_ONLY if dtype == :i32
      ops.each do |op|
        it "computes #{op} in #{dtype}, broadcasting" do
          [[[4, 6, 5], [4, 6, 5]], [[4, 6, 5], [5]], [[4, 1, 5], [6, 1]], [[], [3]], [[1], [0]], [[], []]].each_with_index do |(a, b), i|
            a = values(a, dtype, i)
            b = values(b, dtype, i + 50)
            expect_same(op, kernels.public_send(op, cuda.from(a), cuda.from(b)), cpu::Kernels.public_send(op, a, b))
          end
        end
      end

      it "casts #{dtype} to every dtype" do
        x = values([4, 6, 5], dtype, 3)
        %i[f32 f64 i32].each { |to| expect_same(:cast, kernels.cast(cuda.from(x), to), cpu::Kernels.cast(x, to)) }
      end

      it "takes Ruby numbers on either side, in #{dtype}" do
        x = values([4, 6], dtype, 4)
        y = cuda.from(x)
        n = (dtype == :i32) ? 3 : 0.1
        expect_same(:add, y + n, x + n)
        expect_same(:sub, y - n, x - n)
        expect_same(:mul, y * n, x * n)
        expect_same(:coerce, n - y, n - x)
        next if dtype == :i32

        expect_same(:div, y / n, x / n)
        expect_same(:div, n / y, n / x)
      end
    end

    it "computes powers" do
      %i[f32 f64].each do |dtype|
        x = values([4, 6, 5], dtype, 5)
        expect_same(:square, kernels.pow(cuda.from(x), 2), cpu::Kernels.pow(x, 2))
        [0.5, 3, -1, -1.5, 0].each { |e| expect(ulps(kernels.pow(cuda.from(x), e).to_host, cpu::Kernels.pow(x, e))).to be <= 8 }
      end
    end

    it "raises ArgumentError for dtypes and shapes that don't go together" do
      a = cuda.from(host_array([1, 2, 3], [3]))
      expect { a + cuda.from(host_array([1, 2, 3], [3], :f64)) }.to raise_exception(ArgumentError, message: be =~ /operand 1 is f64, expected f32/)
      expect { a + cuda.from(host_array([1, 2], [2])) }.to raise_exception(ArgumentError, message: be =~ /\[3\] and \[2\] don't broadcast/)
      expect { cuda.from(host_array([1], [1], :i32)) + 0.5 }.to raise_exception(ArgumentError, message: be =~ /not an i32 value/)
      expect { kernels.exp(cuda.from(host_array([1], [1], :i32))) }.to raise_exception(ArgumentError, message: be =~ /needs f32 or f64/)
      expect { a + host_array([1, 2, 3], [3]) }.to raise_exception(TypeError)
    end
  end

  with "reductions" do
    # The sizes around a pass's 32 elements a thread, its square and cube.
    shapes = [[1], [7], [31], [32], [33], [1023], [1024], [1025], [32_769], [3, 1, 5], [9, 300], [300, 9], [2, 3, 4, 5], [2, 70_000], [70_000, 2], [0, 4], [4, 0]]

    %i[f32 f64 i32].each do |dtype|
      it "sums and maximizes #{dtype} over every set of axes" do
        shapes.each_with_index do |shape, i|
          rng = Random.new(i)
          # Integers, whose sums are exact in any order.
          x = host_array(Array.new(shape.reduce(1, :*)) { rng.rand(-1000..1000) }, shape, dtype)
          y = cuda.from(x)
          axes = (0...shape.size).to_a
          (0..shape.size).flat_map { |n| axes.combination(n).to_a }.each do |over|
            [true, false].each do |keepdims|
              %i[reduce_sum reduce_max].each do |op|
                got = kernels.public_send(op, y, over, keepdims).to_host
                want = cpu::Kernels.public_send(op, x, over, keepdims)
                expect([op, shape, over, got.shape, got == want]).to be == [op, shape, over, want.shape, true]
              end
            end
          end
        end
      end
    end

    it "reduces views" do
      x = host_array((0...120).to_a, [4, 6, 5])
      layouts.each do |name, view|
        a = view.call(Maurograd::CPU, x)
        b = view.call(lib, cuda.from(x))
        (0...a.ndim).each { |axis| expect([name, kernels.reduce_sum(b, [axis], false).to_a]).to be == [name, cpu::Kernels.reduce_sum(a, [axis], false).to_a] }
      end
    end

    it "sums f32 in double, and wraps i32 sums" do
      x = host_array([1e8, 1.0, -1e8] * 1000, [3000])
      expect(kernels.reduce_sum(cuda.from(x), [0], false).item).to be == 1000.0
      big = host_array([2**31 - 1, 1, 5], [3], :i32)
      expect(kernels.reduce_sum(cuda.from(big), [0], false).to_host).to be == cpu::Kernels.reduce_sum(big, [0], false)
    end

    it "gives NaN for a maximum with a NaN, in any pass" do
      [0, 31, 32, 1024, 69_999].each do |at|
        x = Array.new(70_000, 1.0)
        x[at] = Float::NAN
        expect(kernels.reduce_max(cuda.from(host_array(x, [70_000])), [0], false).item.nan?).to be == true
      end
    end
  end

  it "pads and joins as the CPU does, views included" do
    x = values([4, 6, 5], :f64, 7)
    layouts.each_value do |view|
      a = view.call(Maurograd::CPU, x)
      b = view.call(lib, cuda.from(x))
      a.ndim.times do |axis|
        expect_same(:pad, kernels.pad(b, axis, 1, 2), cpu::Kernels.pad(a, axis, 1, 2))
        expect_same(:concat, kernels.concat([b, b + 1, b], axis), cpu::Kernels.concat([a, a + 1, a], axis))
      end
    end
    expect { kernels.concat([cuda.zeros([2, 3]), cuda.zeros([2, 4])], 0) }.to raise_exception(ArgumentError, message: be =~ /differ/)
  end

  with "matrix products" do
    # A view of each layout with the given shape, of integers, whose
    # products are exact in any order.
    views = {
      row_major: ->(l, m, n, fill) { fill.call([m, n]) },
      transposed: ->(l, m, n, fill) { l.transpose(fill.call([n, m]), [1, 0]) },
      part: ->(l, m, n, fill) { l.slice(l.slice(fill.call([m + 2, n + 3]), 0, 1, m + 1), 1, 2, n + 2) },
      transposed_part: ->(l, m, n, fill) { l.transpose(l.slice(fill.call([n, m + 3]), 1, 2, m + 2), [1, 0]) },
      broadcast_rows: ->(l, m, n, fill) { l.broadcast_to(fill.call([1, n]), [m, n]) },
      broadcast_columns: ->(l, m, n, fill) { l.broadcast_to(fill.call([m, 1]), [m, n]) }
    }

    %i[f32 f64].each do |dtype|
      it "multiplies #{dtype} matrices in every layout, transposed or not" do
        [[3, 4, 5], [1, 4, 5], [3, 1, 5], [3, 4, 1], [1, 1, 1], [33, 65, 17], [0, 4, 5], [3, 0, 5], [3, 4, 0]].each_with_index do |(m, k, n), i|
          views.keys.product(views.keys, [false, true], [false, true]).each do |va, vb, ta, tb|
            c, want = [lib, Maurograd::CPU].map do |l|
              rng = Random.new(i)
              fill = lambda do |shape|
                x = host_array(Array.new(shape.reduce(1, :*)) { rng.rand(-9..9) }, shape, dtype)
                (l == lib) ? cuda.from(x) : x
              end
              a = views[va].call(l, *(ta ? [k, m] : [m, k]), fill)
              b = views[vb].call(l, *(tb ? [n, k] : [k, n]), fill)
              ((l == lib) ? kernels : cpu::Kernels).matmul(a, b, ta, tb)
            end
            expect([m, k, n, va, vb, ta, tb, c.dtype, c.to_host == want]).to be == [m, k, n, va, vb, ta, tb, dtype, true]
          end
        end
      end
    end

    it "is as precise as f32 allows" do
      a, b = [1, 2].map { |s| Maurograd::CPU::Generator.new(s).normal([300, 300]) }
      exact = cpu::Kernels.matmul(Maurograd::CPU.cast(a, :f64), Maurograd::CPU.cast(b, :f64), false, false)
      got = kernels.matmul(cuda.from(a), cuda.from(b), false, false).to_host
      expect(rel_err(got, exact)).to be < 1e-6
    end

    it "copies only what BLAS can't read" do
      x = cuda.from(host_array((0...12).to_a, [3, 4]))
      expect(lib.blas_layout?(x)).to be == true
      expect(lib.blas_layout?(lib.transpose(x, [1, 0]))).to be == true
      expect(lib.blas_layout?(lib.slice(x, 1, 1, 3))).to be == true
      expect(lib.blas_layout?(lib.broadcast_to(lib.slice(x, 0, 0, 1), [3, 4]))).to be == false
    end

    it "raises ArgumentError for operands that don't go together" do
      x = cuda.from(host_array((0...12).to_a, [3, 4]))
      expect { kernels.matmul(x, x, false, false) }.to raise_exception(ArgumentError, message: be =~ /inner dimensions differ \(4 and 3\)/)
      expect { kernels.matmul(x, lib.reshape(x, [12]), false, false) }.to raise_exception(ArgumentError, message: be =~ /needs a matrix/)
      expect { kernels.matmul(x, kernels.cast(x, :f64), false, true) }.to raise_exception(ArgumentError, message: be =~ /dtypes differ/)
      i = kernels.cast(x, :i32)
      expect { kernels.matmul(i, i, false, true) }.to raise_exception(ArgumentError, message: be =~ /needs f32 or f64/)
    end
  end

  it "makes one-hot arrays, refusing indices out of range" do
    i = host_array([0, 2, 1, 2], [2, 2], :i32)
    %i[f32 f64 i32].each { |dtype| expect_same(:one_hot, kernels.one_hot(cuda.from(i), 3, dtype), cpu::Kernels.one_hot(i, 3, dtype)) }
    [[3], [-1]].each { |bad| expect { kernels.one_hot(cuda.from(host_array(bad, [1], :i32)), 3, :f32) }.to raise_exception(ArgumentError, message: be =~ /out of range/) }
  end

  with "the emitter" do
    it "writes a chain of ops as one kernel, that runs on any shape and layout" do
      k = Maurograd::Codegen::Kernel.new("chain", [1])
      x = k.input(:f32, [1])
      b = k.input(:f32, [1])
      y = k.output(k.apply(:add, k.apply(:mul, x, k.literal(0.5, :f32)), b))
      k.output(k.apply(:cast, k.apply(:greater, y, k.literal(1, :f32)), dtype: :i32))
      program = lib::Emitter.emit(k)
      expect([program.inputs, program.outputs, program.params]).to be == [%i[f32 f32], %i[f32 i32], [0.5, 1]]
      f = lib::Compiler.default.compile(program.source).function(program.name, program.inputs, program.outputs, 2)

      [[[4, 6], [6]], [[2, 3, 5], [3, 1]], [[1000], []]].each do |shapes|
        v, c = shapes.each_with_index.map { |s, i| values(s, :f32, i) }
        sum, mask = f.map([cuda.from(v), cuda.from(c)], [0.5, 1])
        want = v * 0.5 + c
        expect_same(:add, sum, want)
        expect(mask.to_host).to be == Maurograd::CPU.cast(cpu.greater(want, 1.0), :i32)
      end
      a = values([2], :f32, 1)
      expect { f.map([cuda.from(a)], [0.5, 1]) }.to raise_exception(ArgumentError, message: be =~ /takes 2 arrays/)
      expect { f.map([cuda.from(a), cuda.from(a)], []) }.to raise_exception(ArgumentError, message: be =~ /takes 2 numbers/)
    end
  end

  with "the compiler" do
    it "caches machine code on disk" do
      Dir.mktmpdir("maurograd-cuda-") do |dir|
        source = lib::Emitter.reduction(:reduce_max, :i32)
        first = lib::Compiler.new(cache_dir: dir)
        first.compile(source)
        first.compile(source)
        second = lib::Compiler.new(cache_dir: dir)
        second.compile(source)
        expect([first.compiled, second.compiled]).to be == [1, 0]
        expect(Dir.children(dir)).to be == [File.basename(first.path_for(source))]
      end
    end

    it "raises CompileError with NVRTC's message, caching nothing" do
      Dir.mktmpdir("maurograd-cuda-") do |dir|
        expect { lib::Compiler.new(cache_dir: dir).compile("int x = y;") }.to raise_exception(lib::CompileError, message: be =~ /identifier "y" is undefined/)
        expect(Dir.children(dir)).to be == []
      end
    end
  end
end
