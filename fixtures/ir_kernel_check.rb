# Helpers for the IR's differential tests: random inputs, running one op
# through the interpreter on a backend, and comparing with a reference.
module IRKernelCheck
  # Whether the MLX backend can be loaded (MAUROGRAD_REQUIRE_MLX=1 makes
  # the tests that need it fail instead of skipping).
  def self.mlx?
    return true if ENV["MAUROGRAD_REQUIRE_MLX"] == "1"

    Maurograd::Backends.fetch(:mlx)
    true
  rescue LoadError
    false
  end

  # Skips the test if it needs MLX and MLX is not available.
  def skip_unless_backend(backend)
    skip "MLX backend not available" if backend == :mlx && !IRKernelCheck.mlx?
  end

  # A random Numo array of an IR dtype (:f32 or :f64), seeded. kind:
  # :normal; :positive (|n| + 0.1, for log, sqrt, fractional powers);
  # :away (|n| + 0.5, for divisors); :unit (sigmoid(n), in (0, 1), for
  # probabilities); :rows (positive, each row along the last axis summing
  # to 1: probability distributions); :dominant (normal + 3 I, a square
  # matrix far from singular); [:indices, n] (i32 integers in 0...n).
  def ir_input(shape, kind, dtype, seed)
    rng = Random.new(seed)
    size = shape.reduce(1, :*)
    if kind.is_a?(Array)
      return Numo::Int32.cast(Array.new(size) { rng.rand(kind[1]) }).reshape(*shape)
    end

    values = Array.new(size) do
      v = Math.sqrt(-2 * Math.log(1 - rng.rand)) * Math.cos(2 * Math::PI * rng.rand)
      case kind
      when :positive then v.abs + 0.1
      when :away then v.abs + 0.5
      when :unit, :rows then 1.0 / (1.0 + Math.exp(-v))
      else v
      end
    end
    numo = (dtype == :f64) ? Numo::DFloat : Numo::SFloat
    array = shape.empty? ? numo.cast(values.first) : numo.cast(values).reshape(*shape)
    array += numo.eye(shape[0]) * 3 if kind == :dominant
    array /= array.sum(axis: -1, keepdims: true) if kind == :rows
    array
  end

  # One op through the interpreter on a backend, as a Numo array (its
  # first result). The parameters' types come from the inputs (Numo
  # arrays).
  def run_ir(backend, name, inputs, attrs = {}) = run_ir_all(backend, name, inputs, attrs).first

  # Every result of one op through the interpreter, as Numo arrays.
  # decomposed: run the op's decomposition (IR.decompose) instead.
  def run_ir_all(backend, name, inputs, attrs = {}, decomposed: false)
    bk = Maurograd::Backends.fetch(backend)
    f = ir_function(name, inputs, attrs)
    f = Maurograd::IR.decompose(f) if decomposed
    outs = Maurograd::IR::Interpreter.run(f, inputs.map { |a| bk.from(a) }, backend: backend)
    expect(outs.map { |o| bk.ir_dtype(o) }).to be == f.returns.map(&:dtype)
    outs.map { |o| bk.to_numo(o) }
  end

  # A function applying one op to parameters of the inputs' types.
  def ir_function(name, inputs, attrs = {})
    params = inputs.each_with_index.to_h do |a, i|
      [:"x#{i}", Maurograd::IR::Type.new(a.shape, Maurograd::CPU.from_numo(a).dtype)]
    end
    Maurograd::IR::Builder.function(name, **params) { |b, *xs| b.emit(name, *xs, **attrs) }
  end

  # The largest absolute difference, relative to the reference's largest
  # magnitude (shapes must match).
  def rel_err(got, want)
    got = Numo::DFloat.cast(numo(got))
    want = Numo::DFloat.cast(numo(want))
    expect(got.shape).to be == want.shape
    return 0.0 if want.empty?

    ((got - want).abs.max / [want.abs.max, 1e-6].max).to_f
  end
end
