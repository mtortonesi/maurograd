require "ir_gradcheck"

# Every op traced (forward and backward) and run, against eager on the same
# backend: the same results and gradients, bit for bit (on MLX, where the
# trace is lowered, within a few ulps for pow, log1p and normal draws: see
# IRGradCheck#mlx_inexact?). The cases are the gradient rules'
# (IRGradCheck.cases), plus the ops without gradients.
describe "Tracing every op" do
  include IRGradCheck

  non_differentiable = [
    [:greater, [[[2, 3], :normal], [[3], :normal]], {}],
    [:greater_equal, [[[2, 3], :normal], [[2, 3], :normal]], {}],
    [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4}],
    [:cast, [[[2, 3], :normal]], {dtype: :i32}]
  ]
  cases = IRGradCheck.cases + non_differentiable

  # The results, and the inputs' gradients for sum_k <cotangent_k, result_k>,
  # as host arrays: eagerly, or traced and run.
  run = lambda do |backend, name, arrays, attrs, cotangents, traced|
    xs = arrays.map { |a| Maurograd::Tensor.new(a, requires_grad: a.dtype != :i32, backend: backend) }
    body = lambda do
      e = Maurograd::Eager.emitter(xs.first.backend)
      results = Array(e.emit(name, *xs, **attrs))
      terms = results.zip(cotangents).filter_map do |r, ct|
        ct && r.requires_grad && e.reduce_sum(e.mul(r, Maurograd::Tensor.new(ct, backend: backend)))
      end
      terms.reduce { |a, b| e.add(a, b) }&.backward
      results
    end
    trace = Maurograd::Trace.capture(state: xs, &body) if traced
    results = traced ? trace.call : body.call
    [[results.map(&:to_host), xs.map { |t| t.grad && t.backend.to_host(t.grad) }], trace]
  end

  cases.each_with_index do |(name, inputs, attrs, dtype), i|
    [[:cpu, dtype || :f64], [:ruby, dtype || :f64], [:mlx, :f32]].each do |backend, dt|
      next if backend == :mlx && attrs[:dtype] == :f64

      it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend} (#{dt})".squeeze(" ") do
        skip_unless_backend(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
        f = ir_function(name, arrays, attrs)
        cotangents = f.returns.each_with_index.map { |v, k| v.type.float? ? ir_input(v.shape, :normal, v.dtype, (100 * i) + 50 + k) : nil }
        eager, = run.call(backend, name, arrays, attrs, cotangents, false)
        traced, trace = run.call(backend, name, arrays, attrs, cotangents, true)
        expect_matching(traced, eager, inexact: mlx_inexact?(trace))
      end
    end
  end

  it "draws random numbers in program order, as eager does" do
    %i[cpu ruby].each do |backend|
      body = lambda do
        e = Maurograd::Eager.emitter(Maurograd::Backends.fetch(backend))
        e = Maurograd::Trace.current.emitter if Maurograd::Trace.current
        [e.random_normal(shape: [3]), e.random_uniform(shape: [2], dtype: :f64), e.random_bernoulli(shape: [4], p: 0.3)]
      end
      Maurograd.seed!(9)
      eager = body.call.map(&:to_host)
      trace = Maurograd::Trace.capture(backend: backend, &body)
      Maurograd.seed!(9)
      expect(trace.call.map(&:to_host)).to be == eager
    end
  end
end
