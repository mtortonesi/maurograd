require "maurograd"
require "tmpdir"

# Generated kernels (Maurograd::Codegen::Kernel, CEmitter, Runner) against the CPU
# backend's own kernels, bit for bit: every op, dtype and layout, and
# chains of them.
describe Maurograd::Codegen::Kernel do
  def float_unary = %i[neg abs exp log log1p sqrt tanh logistic sin cos relu]

  def float_binary = %i[add sub mul div maximum minimum greater greater_equal relu_grad tanh_grad logistic_grad]

  def int_binary = %i[add sub mul maximum minimum greater greater_equal]

  def exponents = [2, 2.0, 3, 0.5, -0.5, 0.1, -1]

  # The backend's own kernels.
  def cpu = Maurograd::CPU

  def around(&block)
    Dir.mktmpdir("maurograd-kernels-") do |dir|
      @compiler = Maurograd::Codegen::CCompiler.new(cache_dir: dir)
      super
    end
  end

  def build(kernels, **options) = Maurograd::Codegen::Runner.build(kernels, compiler: @compiler, emitter: Maurograd::Codegen::CEmitter.new(**options))

  # Values over the dtype's range, special ones first.
  def values(n, dtype, seed)
    r = Random.new(seed)
    if dtype == :i32
      special = [0, 1, -1, 7, -7, 2**31 - 1, -2**31, 46341, -46341]
      return (special + Array.new(n) { r.rand(-2**31...2**31) }).first(n)
    end
    special = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, Float::NAN, -Float::NAN, Float::INFINITY, -Float::INFINITY,
      1e-40, -1e-40, 2.0**-149, 1e-310, 3.0e38, -3.0e38, 1e300, 88.7, -88.7, 89.0, -104.0, 1e-8, -0.99999, 20.0]
    special + Array.new(n - special.size) do
      v = r.rand * 10.0**r.rand(-12..12) * ((r.rand(2) == 0) ? -1 : 1)
      (r.rand(4) == 0) ? v : v.clamp(-30.0, 30.0)
    end
  end

  def array(shape, dtype, seed)
    n = shape.inject(1, :*)
    cpu.reshape(cpu.array(values([n, 24].max, dtype, seed).first(n), dtype), shape)
  end

  # The bits of x's elements, every NaN as one NaN: compilers don't keep
  # the sign or payload of a NaN (LLVM folds x / -y into -(x / y)), in
  # the backend's kernels as in generated ones.
  def bits(x)
    case x.dtype
    when :f32 then x.to_binary.unpack("L<*").map { |u| ((u & 0x7f800000) == 0x7f800000 && (u & 0x7fffff) != 0) ? :nan : u }
    when :f64 then x.to_binary.unpack("Q<*").map { |u| ((u >> 52) & 0x7ff == 0x7ff && (u & 0xfffffffffffff) != 0) ? :nan : u }
    else x.to_binary.unpack("l<*")
    end
  end

  # The layouts a kernel can read an input of shape [30, 50] in: name,
  # the array passed in, the view the kernel takes of it (ops), and the
  # backend's view of it (the same ops).
  def layouts(dtype, seed)
    {
      contiguous: [array([30, 50], dtype, seed), []],
      transposed: [array([50, 30], dtype, seed), [[:transpose, {perm: [1, 0]}]]],
      inner_broadcast: [array([30, 1], dtype, seed), [[:broadcast_to, {shape: [30, 50]}]]],
      outer_broadcast: [array([50], dtype, seed), [[:broadcast_to, {shape: [30, 50]}]]],
      sliced: [array([30, 60], dtype, seed), [[:slice, {axis: 1, start: 5, stop: 55}]]],
      reshaped: [array([1500], dtype, seed), [[:reshape, {shape: [30, 50]}]]]
    }
  end

  def backend_view(array, ops)
    ops.inject(array) do |x, (op, attrs)|
      case op
      when :transpose then cpu.transpose(x, attrs[:perm])
      when :broadcast_to then cpu.broadcast_to(x, attrs[:shape])
      when :slice then cpu.slice(x, attrs[:axis], attrs[:start], attrs[:stop])
      when :reshape then cpu.reshape(x, attrs[:shape])
      end
    end
  end

  def kernel_view(kernel, array, ops)
    ops.inject(kernel.input(array.dtype, array.shape, array.strides)) { |x, (op, attrs)| kernel.apply(op, x, **attrs) }
  end

  # The backend's kernel for an op.
  def eager(op, args, attrs = {})
    case op
    when :pow then cpu.pow(args[0], attrs[:exponent])
    when :cast then cpu.cast(args[0], attrs[:dtype])
    else cpu.public_send(op, *args)
    end
  end

  # One kernel per case, all in one library: [kernel, inputs, expected].
  def check(cases, **options)
    runners = build(cases.map(&:first), **options)
    runners.zip(cases).each do |runner, (kernel, inputs, expected)|
      expect(runner.accepts?(inputs)).to be == true
      got = runner.call(inputs)
      expect(got.size).to be == expected.size
      got.zip(expected).each_with_index do |(g, e), i|
        got_bits, want_bits = bits(g), bits(e)
        bad = got_bits.each_index.find { |j| got_bits[j] != want_bits[j] }
        inform "#{kernel.name} output #{i}: element #{bad} is #{[g.to_a].flatten[bad]}, not #{[e.to_a].flatten[bad]}" if bad
        expect([kernel.name, i, g.dtype, g.shape, bad]).to be == [kernel.name, i, e.dtype, e.shape, nil]
        expect(got_bits.size).to be == want_bits.size
      end
    end
  end

  def unary_case(name, op, array, ops, attrs = {})
    k = subject.new(name, [30, 50])
    k.output(k.apply(op, kernel_view(k, array, ops), **attrs))
    [k, [array], [eager(op, [backend_view(array, ops)], attrs)]]
  end

  with "one op" do
    it "computes every float unary op as the backend does, in every layout (vForce or libm alike)" do
      cases = %i[f32 f64].flat_map do |dtype|
        layouts(dtype, 1).flat_map do |layout, (array, ops)|
          float_unary.map { |op| unary_case("#{op}_#{dtype}_#{layout}", op, array, ops) } +
            exponents.each_with_index.map { |e, i| unary_case("pow#{i}_#{dtype}_#{layout}", :pow, array, ops, exponent: e) }
        end
      end
      check(cases)
    end

    it "computes i32 neg and abs, wrapping as the backend does" do
      check(layouts(:i32, 2).flat_map { |layout, (array, ops)| %i[neg abs].map { |op| unary_case("#{op}_#{layout}", op, array, ops) } })
    end

    it "casts between every pair of dtypes, out-of-range floats and NaN to INT32_MIN" do
      cases = %i[f32 f64 i32].product(%i[f32 f64 i32]).flat_map do |from, to|
        layouts(from, 3).first(2).map { |layout, (array, ops)| unary_case("cast_#{from}_#{to}_#{layout}", :cast, array, ops, dtype: to) }
      end
      check(cases)
    end

    it "computes every binary op, broadcasting operands and literals as the backend does" do
      cases = %i[f32 f64 i32].flat_map do |dtype|
        ops = (dtype == :i32) ? int_binary : float_binary
        a = array([30, 50], dtype, 4)
        operands = {
          same: [array([30, 50], dtype, 5), ->(k, b) { k.input(dtype, [30, 50]) }],
          row: [array([50], dtype, 6), ->(k, b) { k.input(dtype, [50]) }],
          column: [array([30, 1], dtype, 7), ->(k, b) { k.input(dtype, [30, 1]) }],
          transposed: [cpu.transpose(array([50, 30], dtype, 8), [1, 0]), ->(k, b) { k.input(dtype, [30, 50], b.strides) }]
        }
        ops.flat_map do |op|
          operands.map do |layout, (b, make)|
            k = subject.new("#{op}_#{dtype}_#{layout}", [30, 50])
            x = k.input(dtype, [30, 50])
            k.output(k.apply(op, x, make.call(k, b)))
            k.output(k.apply(op, make.call(k, b), x)) unless layout == :transposed
            want = [eager(op, [a, b])]
            want << eager(op, [b, a]) unless layout == :transposed
            [k, (layout == :transposed) ? [a, b] : [a, b, b], want]
          end + [2, -3].map do |value|
            literal = (dtype == :i32) ? value : value * 0.7
            k = subject.new("#{op}_#{dtype}_lit#{value.abs}", [30, 50])
            x = k.input(dtype, [30, 50])
            k.output(k.apply(op, x, k.literal(literal, dtype)))
            k.output(k.apply(op, k.literal(literal, dtype), x))
            c = cpu.full([], literal, dtype)
            [k, [a], [eager(op, [a, c]), eager(op, [c, a])]]
          end
        end
      end
      check(cases)
    end

    it "computes sin and cos of one value as two calls, as the backend does, not one sincos" do
      rng = Random.new(5)
      cases = %i[f32 f64].map do |dtype|
        # angles of a time embedding: up to 1000 radians
        x = cpu.reshape(cpu.array(Array.new(4096) { rng.rand * 1000.0 * Math.exp(-rng.rand * 9) }, dtype), [256, 16])
        k = subject.new("sincos_#{dtype}", [256, 16])
        v = k.apply(:mul, k.input(dtype, [256, 16]), k.literal(1.0, dtype))
        k.output(k.apply(:sin, v))
        k.output(k.apply(:cos, v))
        y = cpu.mul(x, cpu.full([], 1.0, dtype))
        [k, [x], [cpu.sin(y), cpu.cos(y)]]
      end
      check(cases)
    end

    it "uses libm, as the backend does, for one element, and for a 0-d kernel" do
      cases = [[1, 1], [1], []].flat_map do |shape|
        %i[exp log sqrt tanh logistic log1p].map do |op|
          x = cpu.reshape(cpu.array([0.7312], :f32), shape)
          k = subject.new("#{op}_#{shape.size}", shape)
          k.output(k.apply(op, k.apply(:neg, k.apply(:neg, k.input(:f32, shape)))))
          [k, [x], [eager(op, [cpu.neg(cpu.neg(x))])]]
        end
      end
      check(cases)
    end

    it "computes vector math on computed values as on fresh arrays, across runs and tiles" do
      x = array([30, 50], :f32, 9)
      k = subject.new("runs", [30, 50])
      xi = k.input(:f32, [30, 50])
      a = k.apply(:mul, xi, k.literal(0.25, :f32))
      e = k.apply(:exp, a)
      l = k.apply(:log, k.apply(:abs, e))
      s = k.apply(:logistic, k.apply(:add, l, a))
      t = k.apply(:tanh, k.apply(:sub, s, e))
      k.output(k.apply(:add, t, a))
      k.output(e)
      k.output(s)
      ea = cpu.mul(x, cpu.full([], 0.25, :f32))
      ee = cpu.exp(ea)
      es = cpu.logistic(cpu.add(cpu.log(cpu.abs(ee)), ea))
      et = cpu.tanh(cpu.sub(es, ee))
      check([[k, [x], [cpu.add(et, ea), ee, es]]])
    end

    it "computes libm, not vForce, when told the backend has no vForce (as on Linux)" do
      x = array([30, 50], :f32, 10)
      strided = cpu.transpose(cpu.cast(cpu.transpose(x, [1, 0]), :f32), [1, 0]) # x's values, read strided: libm in the backend
      cases = %i[exp log log1p sqrt tanh logistic].map do |op|
        k = subject.new("#{op}_libm", [30, 50])
        k.output(k.apply(op, k.input(:f32, [30, 50])))
        [k, [x], [eager(op, [strided])]]
      end
      check(cases, vforce: false)
    end
  end

  with "chains" do
    # A random chain of ops over three inputs (one broadcast, one
    # transposed), and the same ops run by the backend.
    def random_chain(name, dtype, seed, shape = [30, 50])
      r = Random.new(seed)
      inputs = [array(shape, dtype, seed), array([shape[1]], dtype, seed + 1), cpu.transpose(array(shape.reverse, dtype, seed + 2), [1, 0])]
      k = subject.new(name, shape)
      kv = inputs.map { |a| k.input(dtype, a.shape, a.strides) }
      ev = inputs.dup
      computed = []
      unary = (dtype == :i32) ? %i[neg abs] : float_unary + %i[pow]
      binary = (dtype == :i32) ? int_binary : float_binary
      14.times do
        pick = -> { (computed.empty? || r.rand(3) == 0) ? r.rand(kv.size) : computed.sample(random: r) }
        if r.rand(2) == 0
          op = unary.sample(random: r)
          attrs = (op == :pow) ? {exponent: exponents.sample(random: r)} : {}
          i = pick.call
          i = 0 if i == 1 # the row input is read through binary ops only
          kv << k.apply(op, kv[i], **attrs)
          ev << eager(op, [ev[i]], attrs)
        else
          op = binary.sample(random: r)
          i, j = pick.call, pick.call
          j = 0 if i == 1 && j == 1 # one operand of the kernel's shape
          kv << k.apply(op, kv[i], kv[j])
          ev << eager(op, [ev[i], ev[j]])
        end
        computed << kv.size - 1
      end
      outs = ([computed.last] + computed.sample(2, random: r)).uniq
      outs.each { |i| k.output(kv[i]) }
      [k, inputs, outs.map { |i| ev[i] }]
    end

    it "computes random chains of ops bit for bit, in f32, f64 and i32" do
      cases = %i[f32 f64 i32].flat_map { |dtype| Array.new(12) { |i| random_chain("chain_#{dtype}_#{i}", dtype, 100 * i + 11) } }
      check(cases)
    end

    it "reads views by rows, and by each element's flat index where rows are short, alike" do
      # [30, 50]: rows of 50, each view's offset computed once a row; [50,
      # 30]: rows of 30 < ROW, offsets from the flat index.
      rows = random_chain("rows", :f32, 7, [30, 50])
      flat = random_chain("flat", :f32, 7, [50, 30])
      source = Maurograd::Codegen::CEmitter.new.emit([rows.first, flat.first])
      expect(source[/void mg_k_rows.*?\n}\n/m]).to be =~ /for \(int64_t o = 0; o < 30; o\+\+\)/
      expect(source[/void mg_k_flat.*?\n}\n/m]).not.to be =~ /int64_t o = /
      check([rows, flat] + Array.new(6) { |i| random_chain("flat_#{i}", %i[f32 f64 i32][i % 3], 300 + i, [50, 30]) })
    end

    it "steps through rows of several outer axes (a convolution's bias, a transpose of the inner two)" do
      x = array([4, 6, 40], :f32, 31)
      bias = cpu.reshape(cpu.array([0.5, -1.0, 2.0, 0.0, -0.25, 3.0], :f32), [6, 1])
      t = array([4, 40, 6], :f32, 33)
      k = subject.new("conv_bias", [4, 6, 40])
      sum = k.apply(:add, k.input(:f32, [4, 6, 40]), k.apply(:broadcast_to, k.input(:f32, [6, 1]), shape: [4, 6, 40]))
      k.output(k.apply(:tanh, k.apply(:mul, sum, k.apply(:transpose, k.input(:f32, [4, 40, 6]), perm: [0, 2, 1]))))
      want = cpu.tanh(cpu.mul(cpu.add(x, cpu.broadcast_to(bias, [4, 6, 40])), cpu.transpose(t, [0, 2, 1])))
      expect(Maurograd::Codegen::CEmitter.new.emit([k])).to be =~ /o < 24;/
      check([[k, [x, bias, t], [want]]])
    end
  end

  with "reductions" do
    # Sums and maxima over every set of axes, of x * b (b broadcast along
    # the outer axes, so that wide kernels loop over rows) and of exp(x)
    # (vForce in f32), against the backend's kernels.
    def check_reductions(shape, dtype, seed)
      inner = [shape.last]
      x = array(shape, dtype, seed)
      b = array(inner, dtype, seed + 1)
      axes = (1..shape.size).flat_map { |n| (0...shape.size).to_a.combination(n).to_a }
      kernels = []
      expected = []
      axes.each_with_index do |ax, j|
        k = subject.new("r#{j}", shape)
        xi = k.input(dtype, shape)
        bi = k.apply(:broadcast_to, k.input(dtype, inner), shape: shape)
        product = k.apply(:mul, xi, bi)
        k.output(k.apply(:reduce_sum, product, axes: ax, keepdims: j.odd?))
        k.output(k.apply(:reduce_max, product, axes: ax, keepdims: j.even?))
        kernels << k
        backend_product = cpu.mul(x, b)
        expected << [cpu.reduce_sum(backend_product, ax, j.odd?), cpu.reduce_max(backend_product, ax, j.even?)]
        next if dtype == :i32

        exp = k.apply(:exp, xi)
        k.output(exp)
        k.output(k.apply(:reduce_sum, exp, axes: ax, keepdims: false))
        expected.last.push(cpu.exp(x), cpu.reduce_sum(cpu.exp(x), ax, false))
      end
      runners = build(kernels)
      runners.zip(expected).each do |runner, want|
        got = runner.call([x, b])
        expect(got.map(&:shape)).to be == want.map(&:shape)
        expect(got.map { |a| bits(a) }).to be == want.map { |a| bits(a) }
      end
    end

    it "breaks ties between signed zeros as the backend does, and sums tails as it does" do
      [[300], [5, 37], [37, 5], [3, 20, 7], [64, 8]].each_with_index do |shape, i|
        %i[f32 f64].each do |dtype|
          rng = Random.new(i)
          n = shape.inject(1, :*)
          # Maxima of zeros of either sign among negatives; sums of values
          # of every magnitude, which round differently in other orders.
          zeros = cpu.reshape(cpu.array(Array.new(n) { [0.0, -0.0, -0.0, -1.0, -rng.rand].sample(random: rng) }, dtype), shape)
          wide = cpu.reshape(cpu.array(Array.new(n) { (rng.rand - 0.5) * 10.0**rng.rand(-8..8) }, dtype), shape)
          axes = (1..shape.size).flat_map { |m| (0...shape.size).to_a.combination(m).to_a }
          kernels = axes.each_with_index.map do |ax, j|
            k = subject.new("z#{j}", shape)
            k.output(k.apply(:reduce_max, k.apply(:neg, k.apply(:neg, k.input(dtype, shape))), axes: ax, keepdims: false))
            k.output(k.apply(:reduce_sum, k.apply(:neg, k.input(dtype, shape)), axes: ax, keepdims: false))
            k
          end
          build(kernels).zip(axes).each do |runner, ax|
            got = runner.call([zeros, wide])
            want = [cpu.reduce_max(zeros, ax, false), cpu.reduce_sum(cpu.neg(wide), ax, false)]
            expect([shape, ax, got.map { |a| bits(a) }]).to be == [shape, ax, want.map { |a| bits(a) }]
          end
        end
      end
    end

    it "sums and maximizes as the backend does, over every set of axes, in rows and tiles" do
      [[1], [9], [1000], [3, 1, 5], [8, 700], [700, 8], [2, 3, 4, 5], [4, 3, 1, 70], [33, 6, 5, 5]].each_with_index do |shape, i|
        %i[f32 f64 i32].each_with_index { |dtype, d| check_reductions(shape, dtype, (10 * i) + d) }
      end
    end
  end

  with "the kernel IR" do
    it "prints a kernel" do
      k = subject.new("p", [2, 3])
      x = k.input(:f32, [3, 2])
      y = k.apply(:exp, k.apply(:transpose, x, perm: [1, 0]))
      k.output(k.apply(:pow, y, exponent: 2))
      expect(k.to_s).to be == <<~IR.chomp
        kernel @p [2x3] {
          %0 = input 0 : f32[3, 2] @0+[2, 1]
          %1 = transpose(%0, perm: [1, 0]) : f32[2, 3] @0+[1, 2]
          %2 = exp(%1) : f32[2, 3]
          %3 = pow(%2, exponent: 2) : f32[2, 3]
          return %3
        }
      IR
    end

    it "prints reductions" do
      k = subject.new("r", [2, 3])
      y = k.apply(:exp, k.input(:f32, [2, 3]))
      k.output(k.apply(:reduce_sum, y, axes: [1], keepdims: true))
      k.output(k.apply(:reduce_max, y, axes: [0, 1], keepdims: false))
      expect(k.to_s).to be == <<~IR.chomp
        kernel @r [2x3] {
          %0 = input 0 : f32[2, 3] @0+[3, 1]
          %1 = exp(%0) : f32[2, 3]
          %2 = reduce_sum(%1, axes: [1], keepdims: true) : f32[2, 1]
          %3 = reduce_max(%1, axes: [0, 1], keepdims: false) : f32[]
          return %2, %3
        }
      IR
    end

    it "refuses what it can't compute" do
      k = subject.new("bad", [2, 3])
      x = k.input(:f32, [2, 3])
      i = k.input(:i32, [2, 3])
      small = k.input(:f32, [3])
      expect { k.apply(:add, x, i) }.to raise_exception(ArgumentError, message: be =~ /dtypes differ/)
      expect { k.apply(:exp, i) }.to raise_exception(ArgumentError, message: be =~ /needs f32 or f64/)
      expect { k.apply(:exp, small) }.to raise_exception(ArgumentError, message: be =~ /kernel's shape/)
      expect { k.apply(:add, x, k.input(:f32, [4])) }.to raise_exception(ArgumentError, message: be =~ /don't broadcast/)
      expect { k.apply(:matmul, x, x) }.to raise_exception(ArgumentError, message: be =~ /can't compute matmul/)
      expect { k.apply(:exp, x, x) }.to raise_exception(ArgumentError, message: be =~ /takes 1 operand/)
      expect { k.apply(:pow, x) }.to raise_exception(ArgumentError, message: be =~ /attributes/)
      expect { k.apply(:transpose, k.apply(:exp, x), perm: [1, 0]) }.to raise_exception(ArgumentError, message: be =~ /views inputs only/)
      strided = k.apply(:transpose, k.input(:f32, [3, 2]), perm: [1, 0])
      expect { k.apply(:reshape, strided, shape: [6]) }.to raise_exception(ArgumentError, message: be =~ /non-contiguous/)
      expect { k.output(x) }.to raise_exception(ArgumentError, message: be =~ /only computed values/)
      expect { k.literal(1.5, :i32) }.to raise_exception(ArgumentError, message: be =~ /not an i32/)
      expect { subject.new("1x", [2]) }.to raise_exception(ArgumentError, message: be =~ /C identifier/)
      e = k.apply(:exp, x)
      sum = k.apply(:reduce_sum, e, axes: [0], keepdims: false)
      expect { k.apply(:reduce_sum, x, axes: [0], keepdims: false) }.to raise_exception(ArgumentError, message: be =~ /reduces computed values only/)
      expect { k.apply(:neg, sum) }.to raise_exception(ArgumentError, message: be =~ /only written out/)
      expect { k.apply(:reduce_max, sum, axes: [0], keepdims: false) }.to raise_exception(ArgumentError, message: be =~ /only written out/)
      [[], [2], [1, 0], [0, 0], nil].each do |axes|
        expect { k.apply(:reduce_sum, e, axes: axes, keepdims: false) }.to raise_exception(ArgumentError, message: be =~ /aren't sorted axes/)
      end
      expect { k.apply(:reduce_sum, e, axes: [0], keepdims: nil) }.to raise_exception(ArgumentError, message: be =~ /keepdims/)
      expect { k.apply(:reduce_sum, e, axes: [0]) }.to raise_exception(ArgumentError, message: be =~ /attributes/)
      expect(k.output(sum)).to be_equal(sum)
      other = subject.new("other", [2, 3])
      expect { k.apply(:exp, other.input(:f32, [2, 3])) }.to raise_exception(ArgumentError, message: be =~ /isn't a value of kernel bad/)
    end

    it "runs only on arrays laid out as generated for" do
      k = subject.new("guard", [2, 3])
      k.output(k.apply(:neg, k.input(:f32, [2, 3])))
      runner = build([k]).first
      x = cpu.reshape(cpu.array([1.0, 2, 3, 4, 5, 6], :f32), [2, 3])
      expect(runner.accepts?([x])).to be == true
      expect(runner.accepts?([cpu.transpose(cpu.reshape(x, [3, 2]), [1, 0])])).to be == false
      expect(runner.accepts?([cpu.cast(x, :f64)])).to be == false
      expect(runner.accepts?([cpu.reshape(x, [3, 2])])).to be == false
      expect(runner.accepts?([x, x])).to be == false
      expect(runner.call([cpu.reshape(x, [3, 2])])).to be_nil
      # Strides along size-1 axes don't matter, as in the backend.
      k1 = subject.new("guard1", [1, 3])
      k1.output(k1.apply(:neg, k1.input(:f32, [1, 3])))
      expect(build([k1]).first.accepts?([cpu.slice(x, 0, 1, 2)])).to be == true
    end

    it "writes empty kernels for no elements, and reductions of nothing" do
      k = subject.new("empty", [0, 3])
      y = k.apply(:exp, k.input(:f32, [0, 3]))
      k.output(y)
      k.output(k.apply(:reduce_sum, y, axes: [0], keepdims: false))
      k.output(k.apply(:reduce_max, y, axes: [0], keepdims: true))
      out = build([k]).first.call([cpu.reshape(cpu.array([], :f32), [0, 3])])
      expect(out.map(&:shape)).to be == [[0, 3], [3], [1, 3]]
      expect(out.drop(1).map { |a| a.to_a.flatten }).to be == [[0.0] * 3, [-Float::INFINITY] * 3]
    end
  end
end
