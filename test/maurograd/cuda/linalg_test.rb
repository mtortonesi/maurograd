require "maurograd"
require "cuda_tests"

# solve, inv and logdet on the GPU (cuSOLVER's), against the CPU's
# (LAPACK's).
describe "CUDA linear systems" do
  include CUDATests

  def kernels = cuda::Kernels

  def lib = Maurograd::CUDA

  # A matrix of normal draws, on the CPU.
  def normals(shape, dtype, seed) = Maurograd::CPU::Generator.new(seed).normal(shape, dtype)

  def matrix(values, dtype = :f64) = Maurograd::CPU.array(values, dtype)

  # The largest difference between the arrays, relative to want's largest
  # value.
  def error(got, want)
    expect(got.shape).to be == want.shape
    expect(got.dtype).to be == want.dtype
    want_values = [want.to_a].flatten
    [got.to_a].flatten.zip(want_values).map { |g, w| (g - w).abs }.max / want_values.map(&:abs).max
  end

  # The backward error of x as the solution of a x = b: how far, relative
  # to a's and x's sizes, a would have to change for x to be exact. Of the
  # order of the rounding error for any a, however ill-conditioned.
  def residual(a, x, b)
    norm = ->(m) { m.to_a.map { |row| [row].flatten.sum(&:abs) }.max }
    a, x, b = [a, x, b].map { |m| Maurograd::CPU.cast(m, :f64) }
    norm.call(cpu::Kernels.matmul(a, x, false, false) - b) / (norm.call(a) * norm.call(x))
  end

  def eye(n, dtype) = matrix(Array.new(n) { |i| Array.new(n) { |j| (i == j) ? 1 : 0 } }, dtype)

  # (Sizes around where cuSOLVER changes algorithm.)
  [1, 2, 3, 17, 64, 200, 520].each do |n|
    %i[f32 f64].each do |dtype|
      it "solves, inverts and takes log-determinants of #{dtype} matrices of #{n}x#{n}" do
        epsilon = (dtype == :f32) ? 2.0**-23 : 2.0**-52
        a = normals([n, n], dtype, n)
        ga = cuda.from(a)
        [1, 5, n + 3].each do |k|
          b = normals([n, k], dtype, n + k)
          expect(residual(a, kernels.solve(ga, cuda.from(b)).to_host, b)).to be < 10 * epsilon
        end
        b = normals([n], dtype, n + 1)
        x = kernels.solve(ga, cuda.from(b)).to_host
        expect(x.shape).to be == [n]
        expect(residual(a, cpu.reshape(x, n, 1), cpu.reshape(b, n, 1))).to be < 10 * epsilon
        expect(residual(a, kernels.inv(ga).to_host, eye(n, dtype))).to be < 10 * epsilon
        # (Its error grows with the condition number: this one is 1e4 at most.)
        want = cpu::Kernels.logdet(Maurograd::CPU.cast(a, :f64)).item
        got = kernels.logdet(ga)
        expect([got.shape, got.dtype]).to be == [[], dtype]
        expect((got.item - want).abs).to be < 1e4 * epsilon * [1, want.abs].max
      end
    end
  end

  it "reads transposed, sliced and broadcast operands, and leaves them as they were" do
    a = normals([6, 6], :f64, 1)
    b = normals([6, 4], :f64, 2)
    wide = normals([8, 9], :f64, 3)
    ga, gb, gw = [a, b, wide].map { |x| cuda.from(x) }
    cl = Maurograd::CPU
    systems = [
      [cl.transpose(a, [1, 0]), lib.transpose(ga, [1, 0]), b, gb],
      [cl.slice(cl.slice(wide, 0, 1, 7), 1, 2, 8), lib.slice(lib.slice(gw, 0, 1, 7), 1, 2, 8), cl.slice(b, 1, 1, 3), lib.slice(gb, 1, 1, 3)],
      [a, ga, cl.broadcast_to(cl.slice(b, 0, 0, 1), [6, 4]), lib.broadcast_to(lib.slice(gb, 0, 0, 1), [6, 4])],
      [a, ga, cpu.reshape(cl.slice(b, 1, 2, 3), 6), cuda.reshape(lib.slice(gb, 1, 2, 3), 6)]
    ]
    systems.each do |m, gm, rhs, grhs|
      expect(error(kernels.solve(gm, grhs).to_host, cpu::Kernels.solve(m, rhs))).to be < 1e-12
      expect(error(kernels.inv(gm).to_host, cpu::Kernels.inv(m))).to be < 1e-12
      expect(error(kernels.logdet(gm).to_host, cpu::Kernels.logdet(m))).to be < 1e-12
    end
    expect([ga, gb, gw].map { |x| bits(x.to_host) }).to be == [a, b, wide].map { |x| bits(x) }
  end

  it "gives contiguous results, the same at every run" do
    a, b = cuda.from(normals([300, 300], :f32, 1)), cuda.from(normals([300, 40], :f32, 2))
    runs = 3.times.map do
      results = [kernels.solve(a, b), kernels.inv(a), kernels.logdet(a)]
      expect(results.all?(&:contiguous?)).to be == true
      results.map { |y| bits(y.to_host) }
    end
    expect(runs.uniq.size).to be == 1
  end

  it "rejects singular matrices, but for logdet, which is -Infinity" do
    zero_row = normals([600, 600], :f64, 4).to_a.tap { |rows| rows[300] = [0.0] * 600 }
    [[[0]], [[1, 2], [2, 4]], [[0] * 3] * 3, zero_row].each do |values|
      %i[f32 f64].each do |dtype|
        a = cuda.from(matrix(values, dtype))
        b = lib.full([values.size], 1, dtype)
        expect { kernels.solve(a, b) }.to raise_exception(ArgumentError, message: be == "solve: singular matrix")
        expect { kernels.inv(a) }.to raise_exception(ArgumentError, message: be == "inv: singular matrix")
        expect(kernels.logdet(a).item).to be == -Float::INFINITY
      end
    end
  end

  # cuSOLVER takes a NaN for a zero, and gives finite results.
  it "gives NaN for matrices with values that aren't finite" do
    [1, 2, 5, 40, 600].each do |n|
      [Float::NAN, Float::INFINITY, -Float::INFINITY].product([0, n * n / 2, (n * n) - 1]).each do |bad, at|
        values = normals([n, n], :f64, n).to_a.flatten
        values[at] = bad
        a = cuda.from(Maurograd::CPU.from_binary(values.pack("d*"), :f64, [n, n]))
        results = [kernels.solve(a, lib.full([n, 2], 1, :f64)), kernels.inv(a), kernels.logdet(a)]
        expect(results.map(&:shape)).to be == [[n, 2], [n, n], []]
        expect(results.all? { |y| [y.to_a].flatten.all?(&:nan?) }).to be == true
      end
    end
  end

  it "keeps a right-hand side's NaN to its column" do
    b = matrix([[1, Float::NAN], [1, 1]])
    x = kernels.solve(cuda.from(matrix([[2, 1], [1, 3]])), cuda.from(b)).to_a
    expect(x.map(&:first).all?(&:finite?)).to be == true
    expect(x.map(&:last).any?(&:nan?)).to be == true
  end

  it "takes empty matrices" do
    a = lib.full([0, 0], 0, :f32)
    expect(kernels.solve(a, lib.full([0, 2], 0, :f32)).shape).to be == [0, 2]
    expect(kernels.solve(lib.full([2, 2], 1, :f32), lib.full([2, 0], 0, :f32)).shape).to be == [2, 0]
    expect(kernels.inv(a).shape).to be == [0, 0]
    expect(kernels.logdet(a).item).to be == 0.0
  end

  it "rejects operands that don't go together" do
    square, ints = lib.full([2, 2], 1, :f32), lib.full([2, 2], 1, :i32)
    [
      [/square/, -> { kernels.solve(lib.full([2, 3], 1, :f32), square) }], [/square/, -> { kernels.inv(lib.full([2, 3], 1, :f32)) }],
      [/square/, -> { kernels.logdet(lib.full([2], 1, :f32)) }], [/f32 or f64/, -> { kernels.inv(ints) }], [/dtypes differ/, -> { kernels.solve(square, ints) }],
      [/b must be/, -> { kernels.solve(square, lib.full([3], 1, :f32)) }], [/b must be/, -> { kernels.solve(square, lib.full([2, 2, 2], 1, :f32)) }],
      [/square/, -> { lib.lu(lib.full([2, 3], 1, :f32)) }], [/contiguous/, -> { lib.lu(lib.transpose(square, [1, 0])) }],
      [/pivots/, -> { lib.lu_solve(square, lib.full([3], 0, :f64), square, false) }], [/square/, -> { lib.diagonal(lib.full([2, 3], 1, :f32)) }]
    ].each { |message, call| expect(&call).to raise_exception(ArgumentError, message: be =~ message) }
  end

  it "leaves no garbage but its result, whatever comes of it" do
    a, b = cuda.from(normals([256, 256], :f64, 1)), cuda.from(normals([256, 4], :f64, 2))
    singular = lib.full([256, 256], 0, :f64)
    calls = [
      [-> { kernels.solve(a, b) }, 256 * 4 * 8], [-> { kernels.inv(a) }, 256 * 256 * 8], [-> { kernels.logdet(a) }, 256],
      [-> { kernels.logdet(singular) }, 256], [-> { expect { kernels.inv(singular) }.to raise_exception(ArgumentError) }, 0]
    ]
    calls.each { |call, _| call.call }
    GC.start
    GC.disable
    calls.each do |call, bytes|
      live = lib.memory[:live]
      call.call
      expect(lib.memory[:live] - live).to be <= bytes
    end
  ensure
    GC.enable
  end
end
