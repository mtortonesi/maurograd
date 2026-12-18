# Test helpers on host arrays (Maurograd::CPU::Array), without Numo: so
# the tests that use only these run on TruffleRuby too, where Numo doesn't
# build.
module HostArrays
  extend self

  # A host array of the given values (row-major) and shape; an empty shape
  # gives a 0-d array of values' one element.
  def host_array(values, shape, dtype = :f32)
    return Maurograd::CPU.array(values.first, dtype) if shape.empty?

    Maurograd::CPU.reshape(Maurograd::CPU.array(values, dtype), shape)
  end

  # x as a host array: a CPU array as it is, a Tensor's or another
  # backend's array copied to the host, Numo arrays (with Numo loaded)
  # keeping their dtype; numbers become 0-d float64 arrays, so that they
  # lose no precision.
  def to_host_array(x)
    return Maurograd::CPU.array(x, :f64) if x.is_a?(Numeric)

    Maurograd::CPU.host(x)
  end

  # x's values (see #to_host_array), row-major, as a flat Ruby Array:
  # Floats (float32 values widened exactly) or Integers.
  def host_values(x)
    a = to_host_array(x)
    return a.to_binary.unpack("l*") if a.dtype == :i32

    Maurograd::CPU.cast(a, :f64).to_binary.unpack("d*")
  end

  # The largest absolute difference between got and want, relative to
  # want's largest magnitude (shapes must match).
  def rel_err(got, want)
    got = to_host_array(got)
    want = to_host_array(want)
    expect(got.shape).to be == want.shape
    g = host_values(got)
    w = host_values(want)
    return 0.0 if w.empty?

    g.zip(w).map { |a, b| (a - b).abs }.max / [w.map(&:abs).max, 1e-6].max
  end
end

Sus::Base.include(HostArrays)
Sus::Context.include(HostArrays)
