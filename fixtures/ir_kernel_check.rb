# Helpers for the IR's differential tests: random inputs, running one op
# through the interpreter on a backend, and comparing with a reference.
# IRKernelCheck.ir_input also works outside tests.
module IRKernelCheck
  include HostArrays

  extend self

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

  # A random host array (Maurograd::CPU::Array) of an IR dtype (:f32 or
  # :f64), seeded. kind: :normal; :positive (|n| + 0.1, for log, sqrt,
  # fractional powers); :away (|n| + 0.5, for divisors); :unit
  # (sigmoid(n), in (0, 1), for probabilities); :rows (positive, each row
  # along the last axis summing to 1: probability distributions);
  # :dominant (normal + 3 I, a square matrix far from singular);
  # [:indices, n] (i32 integers in 0...n). Computed in double precision,
  # rounded once to the dtype.
  def ir_input(shape, kind, dtype, seed)
    rng = Random.new(seed)
    size = shape.reduce(1, :*)
    return host_array(Array.new(size) { rng.rand(kind[1]) }, shape, :i32) if kind.is_a?(Array)

    values = Array.new(size) do
      v = Math.sqrt(-2 * Math.log(1 - rng.rand)) * Math.cos(2 * Math::PI * rng.rand)
      case kind
      when :positive then v.abs + 0.1
      when :away then v.abs + 0.5
      when :unit, :rows then 1.0 / (1.0 + Math.exp(-v))
      else v
      end
    end
    shape[0].times { |i| values[(i * shape[1]) + i] += 3 } if kind == :dominant
    if kind == :rows
      values = values.each_slice(shape.last).flat_map { |row| row.map { |v| v / row.sum } }
    end
    host_array(values, shape, dtype)
  end

  # One op through the interpreter on a backend, as a host array (its
  # first result). The parameters' types come from the inputs (host
  # arrays, or Numo arrays when Numo is loaded).
  def run_ir(backend, name, inputs, attrs = {}) = run_ir_all(backend, name, inputs, attrs).first

  # Every result of one op through the interpreter, as host arrays.
  # decomposed: run the op's decomposition (IR.decompose) instead.
  def run_ir_all(backend, name, inputs, attrs = {}, decomposed: false)
    bk = Maurograd::Backends.fetch(backend)
    f = ir_function(name, inputs, attrs)
    f = Maurograd::IR.decompose(f) if decomposed
    outs = Maurograd::IR::Interpreter.run(f, inputs.map { |a| bk.from(a) }, backend: backend)
    expect(outs.map { |o| bk.ir_dtype(o) }).to be == f.returns.map(&:dtype)
    outs.map { |o| bk.to_host(o) }
  end

  # Runs an IR function through the interpreter on a backend, with host
  # arrays (or Numo arrays, with Numo loaded) in and host arrays out.
  def run_function(function, arrays, backend: :cpu)
    bk = Maurograd::Backends.fetch(backend)
    Maurograd::IR::Interpreter.run(function, arrays.map { |a| bk.from(a) }, backend: backend).map { |o| bk.to_host(o) }
  end

  # A function applying one op to parameters of the inputs' types.
  def ir_function(name, inputs, attrs = {})
    params = inputs.each_with_index.to_h do |a, i|
      a = to_host_array(a)
      [:"x#{i}", Maurograd::IR::Type.new(a.shape, a.dtype)]
    end
    Maurograd::IR::Builder.function(name, **params) { |b, *xs| b.emit(name, *xs, **attrs) }
  end
end
