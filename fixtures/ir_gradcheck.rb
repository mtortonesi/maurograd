require "ir_kernel_check"

# Finite-difference gradient checks through the IR: the gradients that
# IR.vjp's function computes (on the CPU, through the interpreter) against
# central differences of the function itself. The same idea as
# fixtures/gradcheck.rb, for IR functions instead of Tensor code.
module IRGradCheck
  include IRKernelCheck

  # Default step and tolerances, by the precision of the parameters: f64
  # checks are tight; f32 ones (for the C kernels, which are f32 only)
  # loose, as in fixtures/gradcheck.rb.
  TOLERANCES = {f64: {eps: 1e-6, atol: 1e-6, rtol: 1e-5}, f32: {eps: 1e-2, atol: 2e-2, rtol: 2e-2}}.freeze

  # Checks every element of the floating-point inputs (or of those at the
  # indices in `wrt`). The cotangents weighing the function's results are
  # random, seeded.
  def ir_gradcheck(function, inputs, wrt: nil, seed: 42, **tolerances)
    precision = (function.params.any? { |p| p.dtype == :f64 }) ? :f64 : :f32
    eps, atol, rtol = TOLERANCES.fetch(precision).merge(tolerances).values_at(:eps, :atol, :rtol)
    cotangents = function.returns.each_with_index.map do |value, i|
      ir_input(value.shape, :normal, value.dtype, seed + i)
    end
    analytic = Maurograd::IR::Interpreter.run(Maurograd::IR.vjp(function), inputs + cotangents, backend: :cpu)

    loss = lambda do |arrays|
      outs = Maurograd::IR::Interpreter.run(function, arrays, backend: :cpu)
      outs.zip(cotangents).sum { |out, ct| (Numo::DFloat.cast(out) * Numo::DFloat.cast(ct)).sum.to_f }
    end

    wrt ||= function.params.each_index.select { |i| function.params[i].type.float? }
    failures = []
    wrt.each do |i|
      grad = Numo::DFloat.cast(analytic[i]).flatten
      inputs[i].size.times do |k|
        at = ->(delta) { inputs.dup.tap { |a| a[i] = shifted(inputs[i], k, delta) } }
        numeric = (loss.call(at.call(eps)) - loss.call(at.call(-eps))) / (2 * eps)
        next if (grad[k] - numeric).abs <= atol + (rtol * numeric.abs)

        failures << "input #{i}, element #{k}: analytic #{grad[k]}, numeric #{numeric}"
      end
    end
    expect(failures.first(10)).to be == []
  end

  # x with delta added to its k-th element (in row-major order), as a new
  # array.
  def shifted(x, k, delta)
    flat = x.flatten.dup
    flat[k] = flat[k] + delta
    x.shape.empty? ? x.class.cast(flat[0]) : flat.reshape(*x.shape)
  end
end
