# Finite-difference gradient checking for the test suite.
#
# Checks that backward computes the derivative of forward, without
# hand-derived expected values: the gradient backward produces is compared
# with a numerical estimate obtained by running forward alone. For a
# function f with tensor output, the scalar checked is
#
#   L(x) = sum(f(x) * r)
#
# with r a fixed random tensor of f's output shape, so that every output
# element (and so every part of backward) contributes. Then, for each
# element x_i of each checked input, the central difference
#
#   dL/dx_i ~ (L(x + eps e_i) - L(x - eps e_i)) / (2 eps)
#
# is compared with x.grad[i]: they must agree within atol + rtol * |numeric|.
#
# By default inputs are float64 (Numo::DFloat): with float32 the rounding
# error of L, divided by 2 eps, swamps the comparison. Ops that run float32
# kernels whatever their input (the C extension's conv/pool/norm kernels)
# need dtype: Numo::SFloat with a larger eps and looser tolerances.
#
# Usage, in a sus test:
#
#   include GradCheck
#
#   it "checks matmul" do
#     gradcheck([[2, 3], [3, 4]]) { |a, b| a.matmul(b) }
#   end
module GradCheck
  # Checks the gradient of the block with respect to its inputs.
  #
  # @param inputs [Array] one entry per block argument: a shape
  #   (Array<Integer>) for a random input that is checked, a Numo array for
  #   a given input that is checked, or a Tensor, passed as it is and not
  #   checked (e.g. a loss's target)
  # @param range [Range] where random inputs are drawn from, uniformly
  # @param away_from [Array<Float>] points (kinks, e.g. 0 for ReLU) random
  #   inputs keep at least 4 * eps away from
  # @param seed [Integer] for the random inputs and the weights r
  # @param dtype [Class] Numo::DFloat (default) or Numo::SFloat
  # @param eps [Float] the finite-difference step
  # @param atol [Float]
  # @param rtol [Float]
  # @yieldparam tensors [Tensor] the inputs, as tensors
  # @yieldreturn [Tensor] the output
  def gradcheck(inputs, range: -1.0..1.0, away_from: [], seed: 42, dtype: Numo::DFloat,
    eps: nil, atol: nil, rtol: nil, &f)
    single = dtype == Numo::SFloat
    eps ||= single ? 1e-2 : 1e-6
    atol ||= single ? 2e-2 : 1e-6
    rtol ||= single ? 2e-2 : 1e-5

    rng = Random.new(seed)
    arrays = inputs.map do |input|
      case input
      when Maurograd::Tensor then input
      when Numo::NArray then dtype.cast(input)
      else random_array(rng, input, range, away_from, 4 * eps, dtype)
      end
    end
    checked = arrays.each_index.reject { |k| arrays[k].is_a?(Maurograd::Tensor) }

    tensors = arrays.map do |a|
      a.is_a?(Maurograd::Tensor) ? a : Maurograd::Tensor.new(a.dup, requires_grad: true)
    end

    out = f.call(*tensors)
    r = random_array(rng, out.shape, -1.0..1.0, [], 0.0, dtype)
    out.backward(r)

    # L itself is computed on the host in float64, so that only the op's
    # own precision limits the estimate.
    r64 = Numo::DFloat.cast(r)
    loss = lambda do
      Maurograd.no_grad { (Numo::DFloat.cast(f.call(*tensors).to_numo) * r64).sum.to_f }
    end

    failures = []
    checked.each do |k|
      t = tensors[k]
      analytic = t.grad
      if analytic.nil?
        failures << "input #{k}: no gradient"
        next
      end
      analytic = Numo::DFloat.cast(t.backend.to_numo(analytic))
      if analytic.shape != t.shape
        failures << "input #{k}: gradient of shape #{analytic.shape}, input of shape #{t.shape}"
        next
      end

      # CPU arrays are never changed in place: each perturbed input is a
      # new array, made from a Numo copy.
      original = t.data
      host = t.to_numo
      at = lambda do |i, delta|
        shifted = host.dup
        shifted[i] = host[i] + delta
        t.data = t.backend.from(shifted)
        loss.call
      end
      t.size.times do |i|
        plus = at.call(i, eps)
        minus = at.call(i, -eps)
        t.data = original

        numeric = (plus - minus) / (2 * eps)
        a = analytic[i]
        next if (a - numeric).abs <= atol + (rtol * numeric.abs)

        failures << "input #{k}, element #{i}: backward #{a}, numeric #{numeric}"
      end
    end

    expect(failures.first(10)).to be == []
  end

  private

  # Uniform values in range, shape `shape`, at least `margin` away from
  # every point in `away_from`.
  def random_array(rng, shape, range, away_from, margin, dtype)
    n = shape.reduce(1, :*)
    values = Array.new(n) do
      loop do
        v = range.begin + (rng.rand * (range.end - range.begin))
        break v if away_from.all? { |p| (v - p).abs >= margin }
      end
    end
    return dtype.cast(values.first) if shape.empty?

    dtype.cast(values).reshape(*shape)
  end
end
