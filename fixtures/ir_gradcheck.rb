require "ir_kernel_check"

# Finite-difference gradient checks through the IR: the gradients that
# IR.vjp's function computes (through the interpreter, on the CPU backend
# or another) against central differences of the function itself. The same idea as
# fixtures/gradcheck.rb, for IR functions instead of Tensor code.
module IRGradCheck
  include IRKernelCheck

  # Default step and tolerances, by the precision of the parameters: f64
  # checks are tight; f32 ones loose, as in fixtures/gradcheck.rb.
  TOLERANCES = {f64: {eps: 1e-6, atol: 1e-6, rtol: 1e-5}, f32: {eps: 1e-2, atol: 2e-2, rtol: 2e-2}}.freeze

  # The gradient rules' test cases, one or more per differentiable op:
  # [op, [[shape, input kind (see IRKernelCheck#ir_input)], ...], attrs,
  # dtype (nil: f64)].
  def self.cases
    normal = ->(*shapes) { shapes.map { |s| [s, :normal] } }
    binary_shapes = [[[2, 3], [2, 3]], [[2, 3], [3]], [[2, 1, 4], [3, 1]], [[], [4]]]

    cases = [
      [:neg, normal.call([2, 3]), {}], [:abs, normal.call([2, 3]), {}], [:exp, normal.call([2, 3]), {}],
      [:log, [[[2, 3], :positive]], {}], [:log1p, [[[2, 3], :positive]], {}], [:sqrt, [[[2, 3], :positive]], {}],
      [:tanh, normal.call([2, 3]), {}], [:logistic, normal.call([2, 3]), {}], [:tanh, normal.call([]), {}],
      [:sin, normal.call([2, 3]), {}], [:cos, normal.call([2, 3]), {}]
    ]
    [2, 3, 0.5, -1.5].each { |e| cases << [:pow, [[[2, 3], :positive]], {exponent: e}] }
    binary_shapes.each do |shapes|
      %i[add sub mul maximum minimum].each { |name| cases << [name, normal.call(*shapes), {}] }
      cases << [:div, [[shapes[0], :normal], [shapes[1], :away]], {}]
    end
    [{}, {axes: 1}, {axes: [0, 2], keepdims: true}, {axes: -1, keepdims: false}].each do |attrs|
      cases << [:reduce_sum, normal.call([2, 3, 4]), attrs]
      cases << [:reduce_max, normal.call([2, 3, 4]), attrs]
      cases << [:logsumexp, normal.call([2, 3, 4]), attrs]
    end
    cases.concat([
      [:reshape, normal.call([2, 3, 4]), {shape: [4, 6]}],
      [:transpose, normal.call([2, 3, 4]), {perm: [2, 0, 1]}],
      [:broadcast_to, normal.call([3, 1]), {shape: [2, 3, 4]}],
      [:slice, normal.call([2, 5, 3]), {axis: 1, start: 1, stop: 4}],
      [:pad, normal.call([2, 3]), {axis: 0, before: 1, after: 2}],
      [:concat, normal.call([2, 1, 3], [2, 2, 3], [2, 1, 3]), {axis: 1}],
      [:matmul, normal.call([3, 4], [4, 2]), {}],
      [:matmul, normal.call([3, 4], [2, 4]), {transpose_b: true}],
      [:matmul, normal.call([4, 3], [4, 2]), {transpose_a: true}],
      [:matmul, normal.call([4, 3], [2, 4]), {transpose_a: true, transpose_b: true}],
      [:solve, [[[3, 3], :dominant], [[3], :normal]], {}],
      [:solve, [[[3, 3], :dominant], [[3, 2], :normal]], {}],
      [:inv, [[[3, 3], :dominant]], {}],
      [:logdet, [[[3, 3], :dominant]], {}],
      [:relu, normal.call([3, 4]), {}],
      [:relu_grad, normal.call([3, 4], [3, 4]), {}],
      [:log_softmax, normal.call([3, 4]), {}],
      [:log_softmax, normal.call([3, 4, 2]), {axis: 1}],
      [:batchnorm2d, normal.call([2, 3, 2, 3], [3], [3]), {}],
      [:group_norm, normal.call([2, 4, 3], [4], [4]), {groups: 2}],
      # Second derivatives, through the decompositions.
      [:batchnorm2d_statistics, normal.call([2, 3, 2, 3]), {}],
      [:batchnorm2d_grad, normal.call([2, 3, 2, 2], [2, 3, 2, 2], [3]), {}],
      [:group_norm_grad, normal.call([2, 4, 3], [2, 4, 3], [4]), {groups: 2}],
      [:cast, normal.call([2, 3]), {dtype: :f64}, :f32],
      [:conv2d, normal.call([2, 2, 5, 5], [3, 2, 3, 3]), {}],
      [:conv2d, normal.call([1, 2, 7, 8], [3, 2, 3, 3]), {stride: 2, padding: 1}],
      [:conv_transpose2d, normal.call([1, 3, 3, 4], [3, 2, 3, 3]), {stride: 2, padding: 1, output_padding: [1, 0]}],
      [:conv2d_weight_grad, normal.call([1, 2, 5, 5], [1, 3, 3, 3]), {kernel: [3, 3]}],
      [:maxpool2d, normal.call([1, 2, 4, 4]), {kernel: [2, 2], stride: 2}],
      [:maxpool2d, normal.call([1, 2, 5, 5]), {kernel: [3, 3], stride: 2, padding: 1}],
      [:tanh_grad, normal.call([3, 4], [3, 4]), {}],
      [:logistic_grad, normal.call([3, 4], [3, 4]), {}]
    ])
    cases
  end

  # Checks every element of the floating-point inputs (host arrays, or
  # Numo arrays with Numo loaded; or of those at the indices in `wrt`).
  # The cotangents weighing the function's results are random, seeded.
  def ir_gradcheck(function, inputs, wrt: nil, seed: 42, backend: :cpu, **tolerances)
    precision = (function.params.any? { |p| p.dtype == :f64 }) ? :f64 : :f32
    eps, atol, rtol = TOLERANCES.fetch(precision).merge(tolerances).values_at(:eps, :atol, :rtol)
    inputs = inputs.map { |a| to_host_array(a) }
    cotangents = function.returns.each_with_index.map do |value, i|
      ir_input(value.shape, :normal, value.dtype, seed + i)
    end
    weights = cotangents.map { |ct| host_values(ct) }
    bk = Maurograd::Backends.fetch(backend)
    run = lambda do |f, arrays|
      Maurograd::IR::Interpreter.run(f, arrays.map { |a| bk.from(a) }, backend: bk).map { |o| bk.to_host(o) }
    end
    analytic = run.call(Maurograd::IR.vjp(function), inputs + cotangents)

    # Computed in double precision, so that only the function's own
    # precision limits the estimate.
    loss = lambda do |arrays|
      run.call(function, arrays).zip(weights).sum do |out, w|
        host_values(out).zip(w).sum { |o, c| o * c }
      end
    end

    wrt ||= function.params.each_index.select { |i| function.params[i].type.float? }
    failures = []
    wrt.each do |i|
      expect(analytic[i].shape).to be == inputs[i].shape
      grad = host_values(analytic[i])
      grad.size.times do |k|
        at = ->(delta) { inputs.dup.tap { |a| a[i] = shifted(inputs[i], k, delta) } }
        numeric = (loss.call(at.call(eps)) - loss.call(at.call(-eps))) / (2 * eps)
        next if (grad[k] - numeric).abs <= atol + (rtol * numeric.abs)

        failures << "input #{i}, element #{k}: analytic #{grad[k]}, numeric #{numeric}"
      end
    end
    expect(failures.first(10)).to be == []
  end

  # x (a host array) with delta added to its k-th element (in row-major
  # order), as a new array.
  def shifted(x, k, delta)
    values = host_values(x)
    values[k] += delta
    host_array(values, x.shape, x.dtype)
  end

  # Ops whose results MLX may compute differently, in the last bits,
  # inside a compiled function (Backends::MLX::Compiled) than eagerly:
  # MLX compiles a compiled function's kernels when it first runs, with
  # the system's Metal compiler, while its eager kernels come precompiled.
  # pow is evaluated with other math everywhere; log1p, and random_normal
  # (an inverse error function of uniform draws), only with some Metal
  # compilers: GitHub's macOS 26 runners give them 1-2 ulps off.
  MLX_INEXACT_OPS = %i[pow log1p random_normal].freeze

  # Whether a trace runs lowered to MLX with ops of MLX_INEXACT_OPS, whose
  # results then match eager mode's only up to a few float32 ulps.
  #
  # @param trace [Maurograd::Trace]
  def mlx_inexact?(trace)
    executor = trace.executor
    executor.is_a?(Maurograd::Backends::MLX::Compiled) && executor.function.body.any? { |o| MLX_INEXACT_OPS.include?(o.op.name) } if defined?(Maurograd::Backends::MLX::Compiled)
  end

  # got against want, nested Arrays of host arrays (or nil): equal, or with
  # inexact, within a few float32 ulps (relative 1e-5, absolute 1e-6).
  def expect_matching(got, want, inexact: false)
    return expect(got).to(be == want) unless inexact

    flat = ->(v) { Array(v).flat_map { |e| e.is_a?(Array) ? flat.call(e) : [e] } }
    g = flat.call(got)
    w = flat.call(want)
    expect(g.map { |a| a&.shape }).to be == w.map { |a| a&.shape }
    worst = g.zip(w).flat_map do |a, b|
      next [] if a.nil? && b.nil?

      host_values(a).zip(host_values(b)).map { |x, y| (x.nan? && y.nan?) ? 0.0 : (x - y).abs / (1e-6 + (1e-5 * [x.abs, y.abs].max)) }
    end.max || 0.0
    expect(worst).to be <= 1.0
  end
end
