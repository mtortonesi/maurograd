# Differential tests: every IR op, run by the interpreter through a
# backend's kernel table, against today's eager engine on the same backend
# (Tensor methods where there is one, else the backend method the eager
# ops call). CPU in f32 and f64; MLX in f32, where it can be loaded.
describe "IR kernels against the eager engine" do
  mlx_available = lambda do
    Maurograd::Backends.fetch(:mlx)
    true
  rescue LoadError
    false
  end

  # Random inputs: :normal ones, :positive ones (|n| + 0.1, for log, sqrt
  # and fractional powers), or :away ones (|n| + 0.5, for divisors).
  def input(shape, kind, dtype, seed)
    rng = Random.new(seed)
    n = shape.reduce(1, :*)
    values = Array.new(n) do
      v = Math.sqrt(-2 * Math.log(1 - rng.rand)) * Math.cos(2 * Math::PI * rng.rand)
      case kind
      when :positive then v.abs + 0.1
      when :away then v.abs + 0.5
      else v
      end
    end
    numo = (dtype == :f64) ? Numo::DFloat : Numo::SFloat
    shape.empty? ? numo.cast(values.first) : numo.cast(values).reshape(*shape)
  end

  # The op through the interpreter, as a Numo array.
  def run_ir(backend, dtype, name, inputs, attrs)
    bk = Maurograd::Backends.fetch(backend)
    params = inputs.each_with_index.to_h { |a, i| [:"x#{i}", Maurograd::IR::Type.new(a.shape, dtype)] }
    f = Maurograd::IR::Builder.function(name, **params) { |b, *xs| b.emit(name, *xs, **attrs) }
    out, = Maurograd::IR::Interpreter.run(f, inputs.map { |a| bk.from(a) }, backend: backend)
    expect(bk.ir_dtype(out)).to be == dtype
    bk.to_numo(out)
  end

  def rel_err(got, want)
    got = Numo::DFloat.cast(got)
    want = Numo::DFloat.cast(want)
    expect(got.shape).to be == want.shape
    return 0.0 if want.empty?

    ((got - want).abs.max / [want.abs.max, 1e-6].max).to_f
  end

  configs = {"cpu f32" => [:cpu, :f32, 1e-5], "cpu f64" => [:cpu, :f64, 1e-12], "mlx f32" => [:mlx, :f32, 1e-5]}

  tensor = ->(f) { ->(_bk, *ts) { f.call(*ts) } }
  native = ->(f) { ->(bk, *ts) { f.call(bk, *ts.map(&:data)) } }
  binary_shapes = [[[2, 3], [2, 3]], [[2, 3], [3]], [[2, 1, 4], [3, 1]], [[], [4]]]

  cases = [
    [:neg, [[2, 3]], :normal, {}, tensor.call(->(x) { -x })],
    [:abs, [[2, 3]], :normal, {}, native.call(->(bk, x) { bk.abs(x) })],
    [:exp, [[2, 3]], :normal, {}, tensor.call(->(x) { x.exp })],
    [:log, [[2, 3]], :positive, {}, tensor.call(->(x) { x.log })],
    [:log1p, [[2, 3]], :positive, {}, native.call(->(bk, x) { bk.log1p(x) })],
    [:sqrt, [[2, 3]], :positive, {}, native.call(->(bk, x) { bk.sqrt(x) })],
    [:tanh, [[2, 3]], :normal, {}, tensor.call(->(x) { x.tanh })],
    [:logistic, [[2, 3]], :normal, {}, tensor.call(->(x) { x.sigmoid })],
    [:tanh, [[]], :normal, {}, tensor.call(->(x) { x.tanh })]
  ]
  [2, 3, 0.5, -1.5].each do |e|
    cases << [:pow, [[2, 3]], :positive, {exponent: e}, tensor.call(->(x) { x**e })]
  end
  binary_shapes.each do |shapes|
    cases << [:add, shapes, :normal, {}, tensor.call(->(x, y) { x + y })]
    cases << [:sub, shapes, :normal, {}, tensor.call(->(x, y) { x - y })]
    cases << [:mul, shapes, :normal, {}, tensor.call(->(x, y) { x * y })]
    cases << [:div, shapes, :away, {}, tensor.call(->(x, y) { x / y })]
    %i[maximum minimum greater greater_equal].each do |name|
      cases << [name, shapes, :normal, {}, native.call(->(bk, x, y) { bk.public_send(name, x, y) })]
    end
  end
  [[nil, false], [nil, true], [0, false], [-1, true], [[0, 2], false], [[2, 0], true]].each do |axes, keepdims|
    cases << [:reduce_sum, [[2, 3, 4]], :normal, {axes: axes, keepdims: keepdims}, tensor.call(->(x) { x.sum(axis: axes, keepdims: keepdims) })]
  end
  [[[0, 1, 2], false], [[1], false], [[2], true], [[0, 2], true]].each do |axes, keepdims|
    cases << [:reduce_max, [[2, 3, 4]], :normal, {axes: axes, keepdims: keepdims},
      native.call(->(bk, x) { bk.max(x, axis: axes, keepdims: keepdims) })]
  end

  configs.each do |config, (backend, dtype, tol)|
    cases.each_with_index do |(name, shapes, kind, attrs, reference), i|
      it "#{name} #{shapes.inspect} #{attrs.inspect unless attrs.empty?} on #{config}".squeeze(" ") do
        if backend == :mlx && ENV["MAUROGRAD_REQUIRE_MLX"] != "1" && !mlx_available.call
          skip "MLX backend not available"
        end

        inputs = shapes.each_with_index.map { |shape, j| input(shape, kind, dtype, (100 * i) + j) }
        bk = Maurograd::Backends.fetch(backend)
        want = reference.call(bk, *inputs.map { |a| Maurograd::Tensor.new(a, backend: backend) })
        want = want.is_a?(Maurograd::Tensor) ? want.to_numo : bk.to_numo(want)
        expect(rel_err(run_ir(backend, dtype, name, inputs, attrs), want)).to be <= tol
      end
    end
  end

  it "keeps i32 arithmetic and reductions in i32 on the CPU" do
    a = Numo::Int32[[1, -2, 3], [-4, 5, -6]]
    b = Numo::Int32[2, 2, -7]
    {
      [:neg, [a], {}] => -a,
      [:abs, [a], {}] => a.abs,
      [:add, [a, b], {}] => a + b,
      [:sub, [a, b], {}] => a - b,
      [:mul, [a, b], {}] => a * b,
      [:maximum, [a, b], {}] => Numo::Int32[[2, 2, 3], [2, 5, -6]],
      [:minimum, [a, b], {}] => Numo::Int32[[1, -2, -7], [-4, 2, -7]],
      [:greater, [a, b], {}] => Numo::Int32[[0, 0, 1], [0, 1, 1]],
      [:greater_equal, [a, b], {}] => Numo::Int32[[0, 0, 1], [0, 1, 1]],
      [:reduce_sum, [a], {axes: 1}] => Numo::Int32[2, -5],
      [:reduce_sum, [a], {}] => Numo::Int32.cast(-3),
      [:reduce_max, [a], {axes: 0, keepdims: true}] => Numo::Int32[[1, 5, 3]]
    }.each do |(name, inputs, attrs), want|
      got = run_ir(:cpu, :i32, name, inputs, attrs)
      expect(got).to be_a(Numo::Int32)
      expect(got).to be == want
    end
  end

  it "reduces over no axes as the identity" do
    x = input([2, 3], :normal, :f32, 1)
    expect(run_ir(:cpu, :f32, :reduce_sum, [x], {axes: []})).to be == x
    expect(run_ir(:cpu, :f32, :reduce_max, [x], {axes: [], keepdims: true})).to be == x
  end

  it "keeps i32 in i32 on MLX, which does not compare integers yet" do
    skip "MLX backend not available" if ENV["MAUROGRAD_REQUIRE_MLX"] != "1" && !mlx_available.call

    a = Numo::Int32[[1, -2, 3], [-4, 5, -6]]
    b = Numo::Int32[2, 2, -7]
    expect(run_ir(:mlx, :i32, :add, [a, b], {})).to be == a + b
    expect(run_ir(:mlx, :i32, :reduce_sum, [a], {axes: 0})).to be == Numo::Int32[-3, 3, -3]
    expect(run_ir(:mlx, :i32, :maximum, [a, b], {})).to be == Numo::Int32[[2, 2, 3], [2, 5, -6]]
    expect { run_ir(:mlx, :i32, :greater, [a, b], {}) }.to raise_exception(NotImplementedError, message: be =~ /compare float32 arrays only/)
  end
end
