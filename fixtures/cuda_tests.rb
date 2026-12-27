# For the CUDA backend's tests: skips them where the backend can't be
# loaded (no GPU, or no CUDA toolkit). MAUROGRAD_REQUIRE_CUDA=1 makes them
# fail there instead, for machines that are meant to run them.
module CUDATests
  def self.available?
    return true if ENV["MAUROGRAD_REQUIRE_CUDA"] == "1"

    Maurograd::Backends.fetch(:cuda)
    true
  rescue LoadError
    false
  end

  # Around, not before, which sus runs outside the catch(:skip).
  def around(&block)
    return @__assertions__.skip("CUDA backend not available") unless CUDATests.available?

    Maurograd::Backends.fetch(:cuda)
    super
  end

  # Skips the test where the extension is built without cuDNN (with
  # MAUROGRAD_REQUIRE_CUDA=1, fails).
  def needs_cudnn
    return if Maurograd::CUDA.cudnn_version || ENV["MAUROGRAD_REQUIRE_CUDA"] == "1"

    skip("maurograd_cuda is built without cuDNN")
  end

  def cuda = Maurograd::Backends::CUDA

  def cpu = Maurograd::Backends::CPU

  # A host array's bits, NaNs all as one (their payloads differ).
  def bits(x)
    return x.to_binary.unpack("l<*") if x.dtype == :i32

    x.to_binary.unpack((x.dtype == :f32) ? "L<*" : "Q<*").zip([x.to_a].flatten).map { |u, v| v.nan? ? :nan : u }
  end

  # The largest distance between two host arrays' elements, in units in
  # the last place of want's; infinite where only one is NaN, or where
  # infinities differ.
  def ulps(got, want)
    digits, least = (want.dtype == :f32) ? [24, -149] : [53, -1074]
    [got.to_a].flatten.zip([want.to_a].flatten).map { |g, w|
      next 0 if g == w || (g.nan? && w.nan?)
      next Float::INFINITY unless g.finite? && w.finite?

      ulp = 2.0**[((w == 0) ? least : Math.frexp(w)[1] - digits), least].max
      (g - w).abs / ulp
    }.max || 0
  end
end
