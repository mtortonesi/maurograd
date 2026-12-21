require "maurograd"
require "maurograd/backends/ruby"
require "cross_backend"

# The Ruby backend against the CPU backend: every kernel on the same
# inputs, in every dtype, edge values included; its arrays and utilities;
# its random numbers, which must be the CPU backend's; and the
# cross-backend tests of whole models (fixtures/cross_backend.rb).
describe Maurograd::Backends::Ruby do
  let(:ruby) { Maurograd::Backends.fetch(:ruby) }
  let(:cpu_kernels) { Maurograd::Backends::CPU::Kernels }
  let(:ruby_kernels) { Maurograd::Backends::Ruby::Kernels }

  # Tolerances relative to the largest magnitude of the CPU result: the
  # Ruby backend computes float32 in double precision, so it differs from
  # the CPU's float32 results by their rounding.
  def tolerance(dtype) = {f32: 2e-6, f64: 1e-13, i32: 0}.fetch(dtype)

  # Random host data: normal floats (kind :positive: |n| + 0.1; :away:
  # |n| + 0.5; :dominant: a well-conditioned square matrix), or integers
  # in -50..50 for :i32.
  def host(shape, dtype, seed, kind = :normal)
    rng = Random.new(seed)
    n = shape.reduce(1, :*)
    if dtype == :i32
      values = Array.new(n) { rng.rand(-50..50) }
    else
      values = Array.new(n) { Math.sqrt(-2 * Math.log(1 - rng.rand)) * Math.cos(2 * Math::PI * rng.rand) }
      values.map! { |v| v.abs + 0.1 } if kind == :positive
      values.map! { |v| v.abs + 0.5 } if kind == :away
      if kind == :dominant
        shape[0].times { |i| values[(i * shape[0]) + i] += 3 }
      end
    end
    Maurograd::CPU.from_binary(values.pack((dtype == :i32) ? "l<*" : "E*"), (dtype == :i32) ? :i32 : :f64, shape).then do |a|
      (dtype == :f32) ? Maurograd::CPU.cast(a, :f32) : a
    end
  end

  # The values of an array (CPU or Ruby) made comparable (see
  # #exact_value): for edge cases.
  def exact(a)
    a = a.to_host if a.respond_to?(:to_host) && !a.is_a?(Maurograd::CPU::Array)
    [a.dtype, a.shape, Array(a.to_a).flatten.map { |v| exact_value(v) }]
  end

  # A value with NaN and the sign of zero made comparable, and finite
  # floats to 6 significant digits (float32 math functions may differ in
  # the last bit: the CPU backend's vectorized ones are not always
  # correctly rounded).
  def exact_value(v)
    return v unless v.is_a?(Float)
    return :nan if v.nan?
    return [0, 1.0 / v] if v.zero?

    v.finite? ? Float(format("%.5e", v)) : v
  end

  # Runs a kernel on both backends from the same host arrays (plus the
  # attributes) and compares: dtype and shape exactly, values within the
  # dtype's tolerance (or tol).
  def expect_kernel(name, inputs, *attrs, tol: nil)
    want = cpu_kernels.public_send(name, *inputs, *attrs)
    got = ruby_kernels.public_send(name, *inputs.map { |x| x.is_a?(Array) ? x.map { |a| ruby.from(a) } : ruby.from(x) }, *attrs)
    expect_close(got, want, tol)
  end

  def expect_close(got, want, tol = nil)
    expect(got).to be_a(Maurograd::Backends::Ruby::Array)
    got = got.to_host
    expect([got.dtype, got.shape]).to be == [want.dtype, want.shape]
    tol ||= tolerance(want.dtype)
    g = Array(got.to_a).flatten
    w = Array(want.to_a).flatten
    finite = g.zip(w).select { |a, b| a.to_f.finite? && b.to_f.finite? }
    expect(g.zip(w).reject { |pair| finite.include?(pair) }.map { |a, b| exact_value(a) == exact_value(b) }.all?).to be == true
    scale = [finite.map { |_, b| b.to_f.abs }.max || 0.0, 1e-30].max
    worst = finite.map { |a, b| (a - b).abs }.max || 0
    expect(worst / scale).to be <= tol
  end

  it "has a kernel for every op without a decomposition" do
    primitives = Maurograd::IR.registry.reject(&:decompose_rule).map(&:name)
    expect(primitives.reject { |name| ruby_kernels.respond_to?(name) }).to be == []
  end

  describe "kernels against the CPU backend" do
    binary_shapes = [[[2, 3], [2, 3]], [[2, 3], [3]], [[2, 1, 4], [3, 1]], [[], [4]], [[4], []], [[0, 3], [3]]]

    %i[f32 f64].each do |dtype|
      it "computes the unary functions in #{dtype}" do
        x = host([3, 4], dtype, 1)
        positive = host([3, 4], dtype, 2, :positive)
        %i[neg abs exp tanh logistic sin cos relu].each { |name| expect_kernel(name, [x]) }
        %i[log log1p sqrt].each { |name| expect_kernel(name, [positive]) }
        [2, 3, 0.5, -1.5, 0].each { |e| expect_kernel(:pow, [positive], e) }
        expect_kernel(:exp, [host([], dtype, 3)])
      end

      binary_shapes.each_with_index do |(sa, sb), i|
        it "computes the binary kernels of #{sa} and #{sb} in #{dtype}" do
          a = host(sa, dtype, 10 + i)
          b = host(sb, dtype, 20 + i)
          away = host(sb, dtype, 30 + i, :away)
          %i[add sub mul maximum minimum greater greater_equal relu_grad tanh_grad logistic_grad].each do |name|
            expect_kernel(name, [a, b])
          end
          expect_kernel(:div, [a, away])
        end
      end

      it "reduces over axes in #{dtype}" do
        x = host([2, 3, 4], dtype, 40)
        [[[0, 1, 2], false], [[0, 1, 2], true], [[1], false], [[2], true], [[0, 2], false], [[], false], [[], true]].each do |axes, keepdims|
          expect_kernel(:reduce_sum, [x], axes, keepdims)
          expect_kernel(:reduce_max, [x], axes, keepdims)
        end
        expect_kernel(:reduce_sum, [host([], dtype, 41)], [], false)
        expect_kernel(:reduce_sum, [host([3, 0], dtype, 42)], [1], false)
        expect_kernel(:reduce_max, [host([3, 0], dtype, 42)], [1], true)
      end

      it "multiplies, solves and inverts matrices in #{dtype}" do
        [[false, false, [3, 4], [4, 5]], [true, false, [4, 3], [4, 5]], [false, true, [3, 4], [5, 4]], [true, true, [4, 3], [5, 4]]].each do |ta, tb, sa, sb|
          expect_kernel(:matmul, [host(sa, dtype, 50), host(sb, dtype, 51)], ta, tb, tol: (dtype == :f32) ? 1e-6 : 1e-14)
        end
        expect_kernel(:matmul, [host([2, 0], dtype, 52), host([0, 3], dtype, 53)], false, false)
        a = host([4, 4], dtype, 54, :dominant)
        tol = (dtype == :f32) ? 1e-5 : 1e-12
        expect_kernel(:solve, [a, host([4], dtype, 55)], tol: tol)
        expect_kernel(:solve, [a, host([4, 2], dtype, 56)], tol: tol)
        expect_kernel(:inv, [a], tol: tol)
        expect_kernel(:logdet, [a], tol: tol)
        negative = cpu_kernels.neg(a) # negative pivots
        expect_kernel(:solve, [negative, host([4, 3], dtype, 59)], tol: tol)
        expect_kernel(:inv, [negative], tol: tol)
        expect_kernel(:logdet, [host([3, 3], dtype, 57)], tol: tol) # negative determinants too
        expect_kernel(:logdet, [host([0, 0], dtype, 58)])
      end

      [[1, 0], [1, 1], [2, 1], [3, 2]].each do |stride, padding|
        it "convolves with stride #{stride} and padding #{padding} in #{dtype}" do
          x = host([2, 3, 7, 6], dtype, 60)
          w = host([4, 3, 3, 2], dtype, 61)
          tol = (dtype == :f32) ? 1e-6 : 1e-13
          expect_kernel(:conv2d, [x, w], stride, padding, tol: tol)
          y = cpu_kernels.conv2d(x, w, stride, padding)
          g = host(y.shape, dtype, 62)
          expect_kernel(:conv2d_weight_grad, [x, g], [3, 2], stride, padding, tol: tol)
          wt = host([4, 3, 3, 2], dtype, 63)
          [[0, 0], [stride - 1, 0], [0, stride - 1]].uniq.each do |output_padding|
            expect_kernel(:conv_transpose2d, [g, wt], stride, padding, output_padding, tol: tol)
          end
        end
      end

      [[[2, 2], 2, 0], [[3, 3], 2, 1], [[3, 2], 1, 1], [[2, 3], 3, 0]].each do |kernel, stride, padding|
        it "max-pools over #{kernel.join("x")} windows, stride #{stride}, padding #{padding}, in #{dtype}" do
          x = host([2, 3, 7, 8], dtype, 70)
          expect_kernel(:maxpool2d, [x], kernel, stride, padding)
          g = host(cpu_kernels.maxpool2d(x, kernel, stride, padding).shape, dtype, 71)
          expect_kernel(:maxpool2d_grad, [g, x], kernel, stride, padding)
        end
      end
    end

    %i[f32 f64 i32].each do |dtype|
      it "moves values in #{dtype}" do
        x = host([2, 3, 4], dtype, 80)
        expect_kernel(:reshape, [x], [4, 6])
        expect_kernel(:reshape, [host([], dtype, 81)], [1, 1])
        [[2, 0, 1], [0, 1, 2], [1, 2, 0]].each { |perm| expect_kernel(:transpose, [x], perm) }
        expect_kernel(:broadcast_to, [host([3, 1], dtype, 82)], [2, 3, 4])
        expect_kernel(:broadcast_to, [host([], dtype, 83)], [2, 2])
        [[0, 1, 2], [1, 0, 3], [2, 2, 2], [2, 1, 4]].each { |axis, start, stop| expect_kernel(:slice, [x], axis, start, stop) }
        [[0, 1, 0], [1, 2, 1], [2, 0, 3]].each { |axis, before, after| expect_kernel(:pad, [x], axis, before, after) }
        [0, 1, 2].each do |axis|
          parts = [1, 2, 0].map.with_index { |d, i| host(x.shape.dup.tap { |s| s[axis] = d }, dtype, 84 + i) }
          expect_kernel(:concat, [parts], axis)
        end
      end

      it "computes the integer-safe kernels and casts from #{dtype}" do
        x = host([3, 4], dtype, 90)
        y = host([4], dtype, 91)
        %i[neg abs].each { |name| expect_kernel(name, [x]) }
        %i[add sub mul maximum minimum greater greater_equal].each { |name| expect_kernel(name, [x, y]) }
        expect_kernel(:reduce_sum, [x], [1], true)
        expect_kernel(:reduce_max, [x], [0], false)
        %i[f32 f64 i32].each { |to| expect_kernel(:cast, [x], to) }
        expect(exact(ruby_kernels.constant(3, dtype))).to be == exact(cpu_kernels.constant(3, dtype))
      end
    end

    it "one-hot encodes i32 indices into any dtype" do
      indices = Maurograd::CPU.array([[0, 2], [1, 1], [2, 0]], :i32)
      %i[f32 f64 i32].each { |dtype| expect_kernel(:one_hot, [indices], 3, dtype) }
      expect { ruby_kernels.one_hot(ruby.from(Maurograd::CPU.array([0, 3], :i32)), 3, :f32) }.to raise_exception(ArgumentError, message: be =~ /index 3 out of range/)
      expect { ruby_kernels.one_hot(ruby.from(Maurograd::CPU.array([-1], :i32)), 3, :f32) }.to raise_exception(ArgumentError, message: be =~ /index -1 out of range/)
    end
  end

  describe "edge values, exactly as on the CPU backend" do
    let(:nan) { Float::NAN }
    let(:inf) { Float::INFINITY }

    def both(values, dtype) = [Maurograd::CPU.array(values, dtype), ruby.from(Maurograd::CPU.array(values, dtype))]

    def expect_same(name, *args)
      cpu_args = args.map { |a| (a.is_a?(Array) && a.size == 2 && a.first.is_a?(Maurograd::CPU::Array)) ? a.first : a }
      ruby_args = args.map { |a| (a.is_a?(Array) && a.size == 2 && a.first.is_a?(Maurograd::CPU::Array)) ? a.last : a }
      expect(exact(ruby_kernels.public_send(name, *ruby_args))).to be == exact(cpu_kernels.public_send(name, *cpu_args))
    end

    it "propagates NaN and keeps the sign of zero as the C kernels do" do
      %i[f32 f64].each do |dtype|
        a = both([nan, 1.0, -0.0, 0.0, inf, -inf, 2.0], dtype)
        b = both([1.0, nan, 0.0, -0.0, inf, 1.0, -inf], dtype)
        %i[maximum minimum greater greater_equal add mul relu_grad].each { |name| expect_same(name, a, b) }
        %i[relu abs neg exp tanh logistic].each { |name| expect_same(name, a) }
        expect_same(:reduce_max, a, [0], false)
        expect_same(:reduce_max, both([1.0, 2.0, nan], dtype), [0], false)
        signs = both([-1.0, -0.0, 0.0, nan, inf], dtype)
        %i[log sqrt].each { |name| expect_same(name, signs) }
        # Accelerate's float32 log1p gives +0 for -0; IEEE 754 and the
        # Ruby backend, -0.
        expect_same(:log1p, signs) if dtype == :f64
        expect_same(:log1p, both([-2.0, -1.0], dtype))
        expect_same(:pow, both([-8.0, -2.0, 0.0, -0.0, 4.0], dtype), 0.5)
        expect_same(:pow, both([-2.0, 0.0, -0.0], dtype), -1)
        expect_same(:div, both([1.0, -1.0, 0.0], dtype), both([0.0, 0.0, 0.0], dtype))
        expect_same(:cast, both([nan, inf, -inf, 3.7, -3.7, 1e10, 2147483647.0, -2147483648.0, -2147483649.0], :f64), :i32)
      end
    end

    # Rubies before 4.0 have no Math.log1p: the backend's log1p then
    # computes it itself. Against the C kernels' log1p, wherever Ruby runs.
    it "computes log1p without Math.log1p within 2 ulps of C's, and exactly at the edges" do
      ulps = ->(a, b) { (a == b) ? 0 : ([a].pack("G").unpack1("q>") - [b].pack("G").unpack1("q>")).abs }
      random = Random.new(5)
      values = Array.new(2000) { (random.rand < 0.5) ? -random.rand : 10**random.rand(-20.0..20.0) } +
        Array.new(500) { -1 + 10**-random.rand(16.0) } +
        [1e-17, -1e-17, 5e-324, 1e-300, 1e300, Float::MAX, -0.9999999999999999]
      want = cpu_kernels.log1p(Maurograd::CPU.array(values, :f64)).to_a
      got = values.map { |v| ruby_kernels.log1p_fallback(v) }
      expect(got.zip(want).map { |g, w| ulps.call(g, w) }.max).to be <= 2

      edges = [-1.0, -0.0, 0.0, inf, nan]
      expect(edges.map { |v| exact_value(ruby_kernels.log1p_fallback(v)) }).to be == exact(cpu_kernels.log1p(Maurograd::CPU.array(edges, :f64))).last

      # float32, which the Ruby backend computes in double precision and
      # rounds: as C's double log1p, rounded.
      values32 = Maurograd::CPU.array(values, :f32).to_a.select { |v| v > -1 }
      rounded = ->(a) { Maurograd::CPU.array(a, :f32).to_a }
      expect(rounded.call(values32.map { |v| ruby_kernels.log1p_fallback(v) })).to be == rounded.call(cpu_kernels.log1p(Maurograd::CPU.array(values32, :f64)).to_a)
    end

    it "wraps i32 arithmetic around at 32 bits" do
      a = both([7, -7, 2147483647, -2147483648], :i32)
      b = both([1, 1, 2, -1], :i32)
      # The values themselves, not through to_host, whose packing would
      # wrap them too.
      same = lambda do |name, *args|
        want = cpu_kernels.public_send(name, *args.map(&:first)).to_a
        expect(ruby_kernels.public_send(name, *args.map(&:last)).values).to be == Array(want)
      end
      %i[add sub mul].each { |name| same.call(name, a, b) }
      %i[neg abs].each { |name| same.call(name, a) }
      expect(ruby_kernels.reduce_sum(a.last, [0], false).values).to be == [-1]
      expect(ruby_kernels.reduce_sum(both([2147483647, 1, 1], :i32).last, [0], false).values).to be == [-2147483647]
      expect_same(:reduce_max, both([], :i32), [0], false)
    end

    it "rounds to float32 when casting to f32 and from it" do
      tenth = ruby_kernels.cast(ruby.from([0.1]), :f64) # 0.1 as a float32
      expect(tenth.values).to be == [[0.1].pack("e").unpack1("e")]
      exact64 = ruby_kernels.constant(0.1, :f64)
      expect(ruby_kernels.cast(exact64, :f32).values).to be == tenth.values
      thrice = ruby.from([0.1]) * 3.0 # in double
      expect(ruby_kernels.cast(thrice, :f64).values).to be == [[thrice.values.first].pack("e").unpack1("e")]
    end

    it "breaks max-pooling ties toward the first maximum, and lets padding win" do
      x = both([[[[1.0, 1.0, 0.0], [1.0, -1.0, -2.0], [-3.0, -1.0, -1.0]]]], :f64)
      [[[2, 2], 1, 0], [[2, 2], 2, 1], [[3, 3], 1, 1]].each do |kernel, stride, padding|
        shape = cpu_kernels.maxpool2d(x.first, kernel, stride, padding).shape
        g = Maurograd::CPU.reshape(Maurograd::CPU.array(Array.new(shape.reduce(:*)) { |i| i + 1.0 }, :f64), shape)
        expect_same(:maxpool2d, x, kernel, stride, padding)
        expect_same(:maxpool2d_grad, [g, ruby.from(g)], x, kernel, stride, padding)
      end
      nan_first = both([[[[nan, 1.0], [2.0, 0.0]]]], :f64)
      nan_later = both([[[[1.0, nan], [2.0, 0.0]]]], :f64)
      expect_same(:maxpool2d, nan_first, [2, 2], 2, 0)
      expect_same(:maxpool2d, nan_later, [2, 2], 2, 0)
    end

    it "raises for singular matrices, and gives -Infinity as their logdet" do
      singular = both([[1.0, 2.0], [2.0, 4.0]], :f64)
      expect { ruby_kernels.solve(singular.last, ruby.from([1.0, 2.0]).then { |v| ruby_kernels.cast(v, :f64) }) }.to raise_exception(ArgumentError, message: be =~ /singular/)
      expect { ruby_kernels.inv(singular.last) }.to raise_exception(ArgumentError, message: be =~ /singular/)
      expect_same(:logdet, both([[0.0, 0.0], [0.0, 0.0]], :f64))
    end

    it "refuses mixed dtypes, shapes that don't broadcast, and float-only kernels on integers" do
      f32 = ruby.from([1.0, 2.0])
      f64 = ruby_kernels.cast(f32, :f64)
      i32 = ruby_kernels.cast(f32, :i32)
      expect { ruby_kernels.add(f32, f64) }.to raise_exception(ArgumentError, message: be =~ /dtypes differ/)
      expect { ruby_kernels.add(f32, ruby.from([1.0, 2.0, 3.0])) }.to raise_exception(ArgumentError, message: be =~ /don't broadcast/)
      %i[exp log sqrt tanh].each { |name| expect { ruby_kernels.public_send(name, i32) }.to raise_exception(ArgumentError, message: be =~ /needs f32 or f64/) }
      expect { ruby_kernels.div(i32, i32) }.to raise_exception(ArgumentError, message: be =~ /needs f32 or f64/)
      expect { ruby_kernels.reshape(f32, [3]) }.to raise_exception(ArgumentError, message: be =~ /can't take shape/)
      expect { i32 + 1.5 }.to raise_exception(ArgumentError, message: be =~ /not an i32 value/)
    end
  end

  describe "arrays and utilities" do
    it "converts host data both ways, keeping dtypes, rounding float32 on the way out" do
      [[[1.5, -2.25], :f32], [[[1.0, 2.0], [3.0, 4.0]], :f64], [[1, -2, 3], :i32]].each do |values, dtype|
        h = Maurograd::CPU.array(values, dtype)
        a = ruby.from(h)
        expect(a.dtype).to be == dtype
        expect(a.shape).to be == h.shape
        expect(a.to_host).to be == h
        expect(ruby.to_host(a)).to be == h
        expect(numo(a)).to be == h.to_numo
      end
      expect(ruby.from(Numo::DFloat[1, 2]).dtype).to be == :f64
      x = ruby.from([0.1]) * 3.0 # computed in double
      expect(x.values.first).to be == 0.30000000447034836
      expect(x.to_host.to_a).to be == Maurograd::CPU.array([0.1], :f32).then { |h| (h * 3.0).to_a }
      expect(x.item).to be == [0.30000000447034836].pack("e").unpack1("e")
    end

    it "supports Ruby arithmetic, element access, equality and inspection" do
      a = ruby.from([[1.0, 2.0], [3.0, 4.0]])
      expect((a + 1).to_a).to be == [[2.0, 3.0], [4.0, 5.0]]
      expect((2 - a).to_a).to be == [[1.0, 0.0], [-1.0, -2.0]]
      expect((a * a / 2).to_a).to be == [[0.5, 2.0], [4.5, 8.0]]
      expect((a**2).to_a).to be == [[1.0, 4.0], [9.0, 16.0]]
      expect((-a).to_a).to be == [[-1.0, -2.0], [-3.0, -4.0]]
      expect { a**a }.to raise_exception(TypeError)
      expect(a[1, 0]).to be == 3.0
      expect(a[-1, -1]).to be == 4.0
      expect { a[2, 0] }.to raise_exception(IndexError)
      expect(a == ruby.from([[1.0, 2.0], [3.0, 4.0]])).to be == true
      expect(a == ruby_kernels.cast(a, :f64)).to be == false
      expect(a.dup).to be(:equal?, a)
      expect(a.inspect).to be == "#<Maurograd::Backends::Ruby::Array f32[2,2] [[1.0, 2.0], [3.0, 4.0]]>"
      expect(ruby_kernels.constant(2.5, :f64).to_a).to be == 2.5
      expect(ruby.zeros([2, 0, 3]).to_a).to be == [[], []]
      expect(a.values).to be(:frozen?)
    end

    it "has the backend utilities of the CPU backend" do
      h = Maurograd::CPU.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]], :f32)
      a = ruby.from(h)
      cpu = Maurograd::Backends::CPU
      [[:sum, {}], [:sum, {axis: 1}], [:mean, {axis: [0], keepdims: true}], [:max, {axis: 0}], [:mean, {}]].each do |name, opts|
        expect(cpu.public_send(name, h, **opts).to_a).to be == ruby.public_send(name, a, **opts).to_a
      end
      i = Maurograd::CPU.array([1, 2, 3], :i32)
      expect(ruby.sum(ruby.from(i)).to_host).to be == cpu.sum(i)
      expect(ruby.mean(ruby.from(i)).dtype).to be == :f32
      expect(ruby.greater(ruby.from(i), 1).to_host).to be == cpu.greater(i, 1)
      expect(ruby.maximum(a, 0).to_host).to be == cpu.maximum(h, 0)
      expect(ruby.one_hot([0, 2], 3).to_host).to be == cpu.one_hot([0, 2], 3)
      expect(ruby.one_hot(ruby.from(i), 4).to_host).to be == cpu.one_hot(i, 4)
      expect(ruby.reshape(a, 3, 2).shape).to be == [3, 2]
      expect(ruby.transpose(a, 1, 0).to_host).to be == Maurograd::CPU.contiguous(cpu.transpose(h, 1, 0))
      expect(ruby.all_finite?(a)).to be == true
      expect(ruby.all_finite?(ruby.from([1.0, Float::NAN]))).to be == false
      expect(ruby.item(ruby.from([[2.5]]))).to be == 2.5
      expect { ruby.item(a) }.to raise_exception(ArgumentError)
      expect(ruby.ones([2]).to_a).to be == [1.0, 1.0]
      expect(ruby.backend_name).to be == :ruby
    end
  end

  describe "random numbers" do
    it "draws the CPU backend's values for the same seed" do
      %i[f32 f64].each do |dtype|
        Maurograd.seed!(11)
        want = [Maurograd::CPU.generator.normal([7], dtype), Maurograd::CPU.generator.uniform([2, 3], dtype),
          Maurograd::CPU.generator.bernoulli([9], 0.3, dtype), Maurograd::CPU.generator.normal([1], dtype)]
        counter = Maurograd::CPU.generator.counter
        Maurograd.seed!(11)
        got = [ruby_kernels.random_normal([7], dtype), ruby_kernels.random_uniform([2, 3], dtype),
          ruby_kernels.random_bernoulli([9], 0.3, dtype), ruby_kernels.random_normal([1], dtype)]
        expect(got.map(&:to_host)).to be == want
        expect(Maurograd::CPU.generator.counter).to be == counter
      end
    end

    it "computes Philox blocks as the C extension does" do
      [[[0, 0, 0, 0], [0, 0]], [[2**32 - 1] * 4, [2**32 - 1] * 2], [[0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]]].each do |counter, key|
        expect(Maurograd::Backends::Ruby::Philox.philox4x32(counter, key)).to be == Maurograd::CPU.philox4x32(counter, key)
      end
      generator = Maurograd::CPU::Generator.new(5)
      generator.instance_variable_set(:@counter, (2**64) - 1) # wraps around
      values = generator.draw(:uniform, [8], :f32, sampler: Maurograd::Backends::Ruby::Philox)
      expect(generator.counter).to be == 1
      expect(values.to_host).to be == Maurograd::CPU.random(:uniform, [8], :f32, 5, (2**64) - 1).first
    end

    it "gives Dropout the CPU backend's masks" do
      masks = [:cpu, :ruby].map do |b|
        Maurograd.seed!(12)
        Maurograd::Layers::Dropout.new(0.4).forward(Maurograd::Tensor.new(Numo::SFloat.ones(6, 7), backend: b)).to_numo
      end
      expect(masks.first).to be == masks.last
      Maurograd.seed!(13)
      a = Maurograd.randn(3, 4, backend: :ruby).to_numo
      Maurograd.seed!(13)
      expect(Maurograd.randn(3, 4).to_numo).to be == a
    end
  end

  include_context CrossBackend, :ruby, tolerance_scale: 0.1, lenet_batch: 4
end
