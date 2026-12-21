require "maurograd"

# Maurograd::CPU's arrays and kernels (the maurograd_cpu extension) against
# Numo, op by op, for every dtype, on contiguous arrays and on views
# (transposed, offset, broadcast), with NumPy-style broadcasting.
# Numo classes and comparison tolerances per dtype.
module CPUArrayCheck
  DTYPES = %i[f32 f64 i32].to_h { |dtype| [dtype, NumoInterop.numo_class(dtype)] }.freeze
  TOL = {f32: 2e-6, f64: 1e-14, i32: 0}.freeze
end

describe Maurograd::CPU do
  let(:c) { Maurograd::CPU }

  def cpu(x) = Maurograd::CPU.from_numo(x)

  # Values for a dtype: floats in range, or integers in -5..5.
  def values(dtype, shape, range = -2.0..2.0, seed: shape.sum + shape.size)
    rng = Random.new(seed)
    n = shape.reduce(1, :*)
    data = (dtype == :i32) ? Array.new(n) { rng.rand(-5..5) } : Array.new(n) { rng.rand(range) }
    a = CPUArrayCheck::DTYPES.fetch(dtype).cast(data)
    shape.empty? ? CPUArrayCheck::DTYPES.fetch(dtype).cast(data[0]) : a.reshape(*shape)
  end

  # The same values as a CPU array in several layouts: contiguous, a
  # transposed view (strides reversed), and a view at an offset with a
  # stride along the last axis.
  def layouts(x)
    a = cpu(x)
    return {"contiguous" => a} if x.ndim < 2

    rev = (0...x.ndim).to_a.reverse
    transposed = c.transpose(c.contiguous(c.transpose(a, rev)), rev)
    padded = c.pad(c.pad(a, 0, 1, 1), x.ndim - 1, 0, x.shape[-1])
    offset = c.slice(c.slice(padded, 0, 1, 1 + x.shape[0]), x.ndim - 1, 0, x.shape[-1])
    {"contiguous" => a, "transposed view" => transposed, "offset view" => offset}
  end

  def expect_close(got, want, tol)
    expect(got).to be_a(Maurograd::CPU::Array)
    expect(got.shape).to be == want.shape
    expect(got.dtype).to be == numo_dtype(want)
    g = got.to_numo
    if tol.zero?
      expect(g).to be == want
    else
      err = (Numo::DFloat.cast(g) - Numo::DFloat.cast(want)).abs.max.to_f
      scale = [Numo::DFloat.cast(want).abs.max.to_f, 1.0].max
      expect(err).to be <= tol * scale
    end
  end

  it "makes non-contiguous views for its layouts" do
    views = layouts(values(:f32, [3, 4]))
    expect(views.values.map(&:contiguous?)).to be == [true, false, false]
    views.each_value { |v| expect(v.to_numo).to be == views["contiguous"].to_numo }
  end

  with "construction and conversion" do
    it "makes arrays from numbers and nested Arrays" do
      a = c.array([[1, 2, 3], [4, 5, 6]], :f32)
      expect([a.shape, a.dtype, a.ndim, a.size]).to be == [[2, 3], :f32, 2, 6]
      expect(a.to_a).to be == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
      expect(c.array(2.5, :f64).shape).to be == []
      expect(c.array(2.5, :f64).item).to be == 2.5
      expect(c.array([[1, 2]], :i32).to_a).to be == [[1, 2]]
      expect(c.array([], :f32).shape).to be == [0]
      expect { c.array([[1, 2], [3]], :f32) }.to raise_exception(ArgumentError, message: be =~ /ragged/)
      expect { c.array([1.5], :i32) }.to raise_exception(ArgumentError, message: be =~ /not an i32 value/)
      expect { c.array([1], :f16) }.to raise_exception(ArgumentError, message: be =~ /unknown dtype/)
    end

    it "makes zeros and constant arrays" do
      expect(c.zeros([2, 2], :i32).to_a).to be == [[0, 0], [0, 0]]
      expect(c.full([3], 1.5, :f64).to_a).to be == [1.5, 1.5, 1.5]
      expect(c.full([], 7, :f32).item).to be == 7.0
      expect { c.zeros([-1], :f32) }.to raise_exception(ArgumentError)
    end

    CPUArrayCheck::DTYPES.each do |dtype, klass|
      it "round-trips #{dtype} through Numo and binary strings, views included" do
        x = values(dtype, [3, 4])
        expect(cpu(x).to_numo).to be == x
        expect(cpu(x.transpose).to_numo).to be == x.transpose
        expect(cpu(x[1..2, 1..]).to_numo).to be == x[1..2, 1..]
        expect(c.from_binary(cpu(x).to_binary, dtype, [3, 4]).to_numo).to be == x
        expect(cpu(klass.cast(3)).shape).to be == []
        expect(cpu(klass.new(0, 3)).shape).to be == [0, 3]
      end
    end

    it "converts other Numo integer and boolean arrays to i32" do
      expect(cpu(Numo::Int64[1, -2]).to_a).to be == [1, -2]
      expect(cpu(Numo::UInt8[3]).dtype).to be == :i32
      expect(cpu(Numo::SFloat[1, 2].gt(1)).to_a).to be == [0, 1]
      expect { cpu(Numo::DComplex[1]) }.to raise_exception(ArgumentError)
    end

    it "checks binary sizes" do
      expect { c.from_binary("abc", :f32, [1]) }.to raise_exception(ArgumentError, message: be =~ /4 bytes expected/)
    end

    it "reads elements, compares whole arrays and describes itself" do
      a = c.array([[1, 2], [3, 4]], :f32)
      expect(a[1, 0]).to be == 3.0
      expect(a[-1, -1]).to be == 4.0
      expect { a[2, 0] }.to raise_exception(IndexError)
      expect { a[0] }.to raise_exception(ArgumentError)
      expect(c.array(5, :i32)[]).to be == 5
      expect(a == c.array([[1, 2], [3, 4]], :f32)).to be == true
      expect(a == c.array([[1, 2], [3, 5]], :f32)).to be == false
      expect(a == c.array([[1, 2], [3, 4]], :f64)).to be == false
      expect(a == c.transpose(c.transpose(a, [1, 0]), [1, 0])).to be == true
      expect(a.inspect).to be == "#<Maurograd::CPU::Array f32[2,2] [[1.0, 2.0], [3.0, 4.0]]>"
      expect(c.zeros([100], :f32).inspect).to be == "#<Maurograd::CPU::Array f32[100] [100 values]>"
      expect { a.item }.to raise_exception(ArgumentError)
    end
  end

  with "elementwise kernels" do
    unary = {
      neg: [->(x) { -x }, nil, %i[f32 f64 i32]],
      abs: [->(x) { x.abs }, nil, %i[f32 f64 i32]],
      exp: [->(x) { Numo::NMath.exp(x) }, nil, %i[f32 f64]],
      log: [->(x) { Numo::NMath.log(x) }, 0.1..4.0, %i[f32 f64]],
      log1p: [->(x) { Numo::NMath.log1p(x) }, -0.9..4.0, %i[f32 f64]],
      sqrt: [->(x) { Numo::NMath.sqrt(x) }, 0.0..4.0, %i[f32 f64]],
      tanh: [->(x) { Numo::NMath.tanh(x) }, nil, %i[f32 f64]],
      logistic: [->(x) { 1.0 / (Numo::NMath.exp(-x) + 1.0) }, nil, %i[f32 f64]],
      sin: [->(x) { Numo::NMath.sin(x) }, nil, %i[f32 f64]],
      cos: [->(x) { Numo::NMath.cos(x) }, nil, %i[f32 f64]],
      relu: [->(x) { x * x.gt(0) }, nil, %i[f32 f64]]
    }
    unary.each do |name, (ref, range, dtypes)|
      dtypes.each do |dtype|
        it "computes #{name} on #{dtype}, in every layout" do
          x = values(dtype, [5, 7], range || (-2.0..2.0))
          layouts(x).each_value { |a| expect_close(c.public_send(name, a), ref.call(x), CPUArrayCheck::TOL[dtype]) }
          expect_close(c.public_send(name, cpu(values(dtype, [], range || (-2.0..2.0)))), ref.call(values(dtype, [], range || (-2.0..2.0))), CPUArrayCheck::TOL[dtype])
        end
      end
    end

    it "computes large f32 arrays through the vectorized paths" do
      x = values(:f32, [300, 70])
      unary.each do |name, (ref, range, _)|
        xr = range ? values(:f32, [300, 70], range) : x
        expect_close(c.public_send(name, cpu(xr)), ref.call(xr), CPUArrayCheck::TOL[:f32])
      end
    end

    it "rejects float functions on i32" do
      expect { c.exp(cpu(values(:i32, [3]))) }.to raise_exception(ArgumentError, message: be =~ /exp needs f32 or f64/)
      expect { cpu(values(:i32, [3])) / 2 }.to raise_exception(ArgumentError, message: be =~ /div needs f32 or f64/)
    end

    %i[f32 f64].each do |dtype|
      it "raises #{dtype} arrays to numeric powers" do
        x = values(dtype, [4, 3], 0.1..3.0)
        [2, 3, 0.5, -1, 1.5].each do |e|
          expect_close(c.pow(cpu(x), e), x**e, CPUArrayCheck::TOL[dtype] * 4)
          expect_close(cpu(x)**e, x**e, CPUArrayCheck::TOL[dtype] * 4)
        end
      end
    end

    binary = {
      add: ->(a, b) { a + b },
      sub: ->(a, b) { a - b },
      mul: ->(a, b) { a * b },
      div: ->(a, b) { a / b },
      maximum: ->(a, b) { a.class.maximum(a, b) },
      minimum: ->(a, b) { a.class.minimum(a, b) },
      greater: ->(a, b) { a.class.cast(a.gt(b)) },
      greater_equal: ->(a, b) { a.class.cast(a.ge(b)) }
    }
    shapes = [[[3, 4], [3, 4]], [[3, 4], [4]], [[3, 1], [1, 4]], [[2, 1, 3], [4, 1]], [[], [3, 2]], [[2, 3, 1, 2, 2], [3, 4, 1, 1]]]
    binary.each do |name, ref|
      CPUArrayCheck::DTYPES.each_key do |dtype|
        next if name == :div && dtype == :i32

        it "computes #{name} on #{dtype}, broadcasting, in every layout" do
          shapes.each do |sa, sb|
            a = values(dtype, sa, 0.5..2.0, seed: 1)
            b = values(dtype, sb, 0.5..2.0, seed: 2)
            b = (b * 0).round if dtype == :i32 && name == :div
            layouts(a).each_value do |la|
              layouts(b).each_value do |lb|
                expect_close(c.public_send(name, la, lb), ref.call(a, b), CPUArrayCheck::TOL[dtype])
                expect_close(c.public_send(name, lb, la), ref.call(b, a), CPUArrayCheck::TOL[dtype])
              end
            end
          end
        end
      end
    end

    activation_grads = {
      relu_grad: ->(g, x) { g * x.gt(0) },
      tanh_grad: ->(g, y) { g * (1 - (y * y)) },
      logistic_grad: ->(g, y) { g * (y * (1 - y)) }
    }
    activation_grads.each do |name, ref|
      %i[f32 f64].each do |dtype|
        it "computes #{name} on #{dtype}, broadcasting, in every layout" do
          [[[3, 4], [3, 4]], [[3, 4], [4]], [[3, 1], [1, 4]], [[300, 70], [300, 70]]].each do |sg, sx|
            g, x = values(dtype, sg, seed: 1), values(dtype, sx, seed: 2)
            layouts(g).each_value do |lg|
              layouts(x).each_value { |lx| expect_close(c.public_send(name, lg, lx), ref.call(g, x), CPUArrayCheck::TOL[dtype]) }
            end
          end
        end
      end
    end

    it "gives 0 for relu of NaN, and refuses i32 activations" do
      expect(c.relu(c.array([Float::NAN, -1, 2], :f32)).to_a).to be == [0.0, 0.0, 2.0]
      expect { c.relu(c.array([1], :i32)) }.to raise_exception(ArgumentError, message: be =~ /relu needs/)
      expect { c.relu_grad(c.array([1], :i32), c.array([1], :i32)) }.to raise_exception(ArgumentError, message: be =~ /relu_grad needs/)
    end

    it "takes Ruby numbers on either side, in the array's dtype" do
      a = c.array([1, 2], :f32)
      expect((a + 1).to_a).to be == [2.0, 3.0]
      expect((2.0 - a).to_a).to be == [1.0, 0.0]
      expect((a * 0.5).dtype).to be == :f32
      expect((3 * c.array([1, 2], :i32)).to_a).to be == [3, 6]
      expect((-a).to_a).to be == [-1.0, -2.0]
      expect(c.maximum(a, 1.5).to_a).to be == [1.5, 2.0]
      expect(c.greater(2, a).to_a).to be == [1.0, 0.0]
      expect { c.add(1, 2) }.to raise_exception(TypeError)
      expect { c.array([1], :i32) + 0.5 }.to raise_exception(ArgumentError, message: be =~ /not an i32 value/)
      expect { a + "x" }.to raise_exception(TypeError)
    end

    it "rejects mixed dtypes and shapes that don't broadcast" do
      expect { c.array([1], :f32) + c.array([1], :f64) }.to raise_exception(ArgumentError, message: be =~ /add: dtypes differ: f32, f64/)
      expect { c.zeros([2, 3], :f32) + c.zeros([2], :f32) }.to raise_exception(ArgumentError, message: be =~ /don't broadcast/)
    end

    it "propagates NaN through maximum and minimum" do
      nan = c.array([Float::NAN, 1.0], :f32)
      one = c.array([2.0, Float::NAN], :f32)
      expect(c.maximum(nan, one).to_a.map(&:nan?)).to be == [true, true]
      expect(c.minimum(one, nan).to_a.map(&:nan?)).to be == [true, true]
    end

    it "wraps i32 arithmetic around on overflow" do
      big = c.array([2_147_483_647], :i32)
      expect((big + 1).to_a).to be == [-2_147_483_648]
      expect((-c.array([-2_147_483_648], :i32)).to_a).to be == [-2_147_483_648]
    end

    it "casts between every pair of dtypes" do
      CPUArrayCheck::DTYPES.each do |from, from_class|
        x = values(from, [3, 5], -3.0..3.0)
        layouts(x).each_value do |a|
          CPUArrayCheck::DTYPES.each do |to, to_class|
            got = c.cast(a, to)
            want = to_class.cast(x)
            expect(got.to_numo).to be == want
          end
        end
        expect(from_class).to be_a(Class)
      end
      expect(c.cast(c.array([-1.7, 2.9, Float::NAN], :f64), :i32).to_a).to be == [-1, 2, -2_147_483_648]
    end

    it "tells whether every value is finite" do
      expect(c.all_finite?(c.array([1, 2], :f32))).to be == true
      expect(c.all_finite?(c.array([1, Float::INFINITY], :f32))).to be == false
      expect(c.all_finite?(c.transpose(c.array([[1, 2], [Float::NAN, 3]], :f64), [1, 0]))).to be == false
      expect(c.all_finite?(c.array([1], :i32))).to be == true
    end
  end

  with "reductions" do
    axes_cases = [nil, [0], [1], [2], [0, 2], [1, 2], [0, 1, 2], [-1]]
    CPUArrayCheck::DTYPES.each_key do |dtype|
      it "sums and maximizes #{dtype} over any axes, in every layout" do
        x = values(dtype, [3, 4, 5])
        layouts(x).each_value do |a|
          axes_cases.each do |axes|
            [false, true].each do |keep|
              numo_axes = axes&.map { |ax| ax % 3 }
              sum = numo_axes ? x.sum(axis: numo_axes, keepdims: keep) : x.sum(keepdims: keep)
              max = numo_axes ? x.max(axis: numo_axes, keepdims: keep) : x.max(keepdims: keep)
              sum = CPUArrayCheck::DTYPES.fetch(dtype).cast(sum)
              expect_close(c.reduce_sum(a, axes, keep), sum, CPUArrayCheck::TOL[dtype] * 10)
              expect_close(c.reduce_max(a, axes, keep), CPUArrayCheck::DTYPES.fetch(dtype).cast(max), 0)
            end
          end
        end
      end
    end

    it "returns the array itself for no axes" do
      a = c.array([1, 2], :f32)
      expect(c.reduce_sum(a, [], false)).to be(:equal?, a)
    end

    it "sums f32 in double precision" do
      a = c.full([1_000_000], 0.1, :f32)
      expect((c.reduce_sum(a, nil, false).item - 100_000.0).abs).to be < 0.01
    end

    it "propagates NaN through max, and gives -Infinity over nothing" do
      expect(c.reduce_max(c.array([1, Float::NAN, 2], :f32), nil, false).item.nan?).to be == true
      long = Array.new(37) { |i| i.to_f }
      long[21] = Float::NAN
      expect(c.reduce_max(c.array([long, long.reverse, long.map { 1.0 }], :f64), [1], false).to_a.map(&:nan?)).to be == [true, true, false]
      expect(c.reduce_max(c.array(long.map { |v| v.nan? ? -1.0 : v }, :f32), [0], false).item).to be == 36.0
      expect(c.reduce_max(c.zeros([0, 2], :f32), [0], false).to_a).to be == [-Float::INFINITY, -Float::INFINITY]
      expect(c.reduce_sum(c.zeros([0, 2], :f32), [0], false).to_a).to be == [0.0, 0.0]
    end

    it "rejects bad axes" do
      a = c.zeros([2, 3], :f32)
      expect { c.reduce_sum(a, [2], false) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
      expect { c.reduce_sum(a, [0, 0], false) }.to raise_exception(ArgumentError, message: be =~ /repeated/)
    end
  end

  with "shape kernels" do
    it "reshapes contiguous data as a view, and copies views" do
      a = cpu(values(:f32, [2, 6]))
      r = c.reshape(a, [3, 4])
      expect(r.contiguous?).to be == true
      expect(r.to_numo).to be == a.to_numo.reshape(3, 4)
      t = c.transpose(a, [1, 0])
      expect(c.reshape(t, [12]).to_numo).to be == a.to_numo.transpose.flatten
      expect(c.reshape(a, []).shape).to be == [] if a.size == 1
      expect(c.reshape(c.array([5], :f32), []).item).to be == 5.0
      expect { c.reshape(a, [5]) }.to raise_exception(ArgumentError, message: be =~ /can't take shape/)
    end

    it "transposes, broadcasts and slices as views" do
      x = values(:f64, [2, 3, 4])
      a = cpu(x)
      expect(c.transpose(a, [2, 0, 1]).to_numo).to be == x.transpose(2, 0, 1)
      expect { c.transpose(a, [0, 0, 1]) }.to raise_exception(ArgumentError, message: be =~ /not a permutation/)
      b = c.broadcast_to(cpu(values(:f64, [3, 1])), [2, 3, 4])
      expect(b.strides).to be == [0, 1, 0]
      expect(b.to_numo).to be == Numo::DFloat.new(2, 3, 4).fill(0) + values(:f64, [3, 1])
      expect { c.broadcast_to(a, [3, 3, 4]) }.to raise_exception(ArgumentError)
      expect(c.slice(a, 1, 1, 3).to_numo).to be == x[true, 1...3, true]
      expect(c.slice(a, -1, 0, 0).shape).to be == [2, 3, 0]
      expect { c.slice(a, 1, 2, 4) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
    end

    it "pads and concatenates, views included" do
      x = values(:i32, [3, 4])
      layouts(x).each_value do |a|
        padded = c.pad(a, 1, 2, 1)
        expect(padded.shape).to be == [3, 7]
        expect(padded.to_numo[true, 2...6]).to be == x
        expect(padded.to_numo[true, 0...2].abs.sum).to be == 0
        joined = c.concat([a, c.zeros([3, 2], :i32), a], 1)
        expect(joined.to_numo).to be == Numo::Int32.hstack([x, Numo::Int32.zeros(3, 2), x])
      end
      expect { c.concat([c.zeros([2], :f32), c.zeros([2], :f64)], 0) }.to raise_exception(ArgumentError)
      expect { c.pad(c.zeros([2], :f32), 0, -1, 0) }.to raise_exception(ArgumentError)
    end

    it "takes rows by index" do
      x = values(:f32, [5, 2, 3])
      layouts(x).each_value do |a|
        expect(c.take(a, [4, 0, 0, -1]).to_numo).to be == x[[4, 0, 0, 4], true, true]
        expect(c.take(a, c.array([1, 2], :i32)).to_numo).to be == x[[1, 2], true, true]
      end
      expect { c.take(cpu(x), [5]) }.to raise_exception(IndexError)
    end

    it "makes one-hot arrays from integer or float indices" do
      expect(c.one_hot(c.array([[2, 0]], :i32), 3, :f64).to_a).to be == [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]
      expect(c.one_hot(c.array([1.0], :f32), 2, :i32).to_a).to be == [[0, 1]]
      expect { c.one_hot(c.array([3], :i32), 3, :f32) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
    end
  end

  with "linear algebra" do
    %i[f32 f64].each do |dtype|
      it "multiplies #{dtype} matrices with every transpose flag and layout" do
        a = values(dtype, [4, 5], seed: 3)
        b = values(dtype, [5, 3], seed: 4)
        tol = CPUArrayCheck::TOL[dtype] * 10
        layouts(a).each_value do |la|
          layouts(b).each_value do |lb|
            expect_close(c.matmul(la, lb, false, false), a.dot(b), tol)
          end
        end
        at, bt = cpu(a.transpose.dup), cpu(b.transpose.dup)
        expect_close(c.matmul(at, cpu(b), true, false), a.dot(b), tol)
        expect_close(c.matmul(cpu(a), bt, false, true), a.dot(b), tol)
        expect_close(c.matmul(at, bt, true, true), a.dot(b), tol)
        expect_close(c.matmul(c.transpose(cpu(a), [1, 0]), cpu(b.transpose.dup), true, true), a.dot(b), tol)
        expect_close(c.matmul(cpu(a[0...1, true]), cpu(b), false, false), a[0...1, true].dot(b), tol)
        expect_close(c.matmul(cpu(a), cpu(b[true, 1...2]), false, false), a.dot(b[true, 1...2]), tol)
        expect(c.matmul(c.zeros([2, 0], dtype), c.zeros([0, 3], dtype), false, false).to_a).to be == [[0.0] * 3] * 2
      end

      it "solves, inverts and takes log-determinants of #{dtype} matrices" do
        n = 4
        a = values(dtype, [n, n], seed: 5) + CPUArrayCheck::DTYPES.fetch(dtype).eye(n) * 4
        rhs = values(dtype, [n, 2], seed: 6)
        tol = (dtype == :f32) ? 1e-5 : 1e-12
        layouts(a).each_value do |la|
          expect_close(c.solve(la, cpu(rhs)), Numo::Linalg.solve(a, rhs), tol)
          expect_close(c.solve(la, cpu(rhs[true, 0])), Numo::Linalg.solve(a, rhs[true, 0]), tol)
          expect_close(c.inv(la), Numo::Linalg.inv(a), tol)
          expect_close(c.logdet(la), CPUArrayCheck::DTYPES.fetch(dtype).cast(Numo::Linalg.slogdet(a)[1]), tol)
        end
        neg = a.dup
        neg[0, true] *= -1
        expect_close(c.logdet(cpu(neg)), CPUArrayCheck::DTYPES.fetch(dtype).cast(Numo::Linalg.slogdet(neg)[1]), tol)
      end
    end

    it "rejects singular, non-square and integer matrices" do
      singular = c.array([[1, 2], [2, 4]], :f64)
      expect { c.solve(singular, c.array([1, 1], :f64)) }.to raise_exception(ArgumentError, message: be =~ /singular/)
      expect { c.inv(singular) }.to raise_exception(ArgumentError, message: be =~ /singular/)
      expect(c.logdet(singular).item).to be == -Float::INFINITY
      expect { c.inv(c.zeros([2, 3], :f32)) }.to raise_exception(ArgumentError, message: be =~ /square/)
      expect { c.matmul(c.zeros([2, 3], :i32), c.zeros([3, 2], :i32), false, false) }.to raise_exception(ArgumentError, message: be =~ /f32 or f64/)
      expect { c.matmul(c.zeros([2, 3], :f32), c.zeros([2, 3], :f32), false, false) }.to raise_exception(ArgumentError, message: be =~ /inner dimensions/)
    end
  end
end
