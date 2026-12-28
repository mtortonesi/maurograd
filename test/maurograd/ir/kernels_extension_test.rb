require "ir_kernel_check"

# The extension ops: native kernels (CPU f32) against their decompositions,
# and every backend's result (native or decomposed) against the eager
# engine (Tensors and layers).
describe "IR extension ops" do
  include IRKernelCheck

  # The eager engine's [output] or [dx, dgamma, dbeta] for a normalization.
  norm = lambda do |grad, &f|
    lambda do |_bk, *ts|
      next [f.call(*ts)] unless grad

      g, x, gamma = ts
      x, gamma = [x, gamma].map { |t| Maurograd::Tensor.new(t.data, requires_grad: true, backend: t.backend) }
      beta = Maurograd::Tensor.new(gamma.to_host * 0, requires_grad: true, backend: gamma.backend)
      f.call(x, gamma, beta).backward(g.data)
      [x.grad, gamma.grad, beta.grad]
    end
  end
  batchnorm = lambda do |x, gamma, beta|
    bn = Maurograd::Layers::BatchNorm2D.new(x.shape[1], eps: 1e-3).to(x.backend)
    float64!(bn) if x.dtype == :f64
    bn.gamma, bn.beta = gamma, beta
    bn.call(x)
  end
  group_norm = ->(x, gamma, beta) { Maurograd::Eager.emitter(x.backend).group_norm(x, gamma, beta, groups: 2, eps: 1e-3) }
  image = [[2, 4, 3, 5], :normal]
  channels = [[4], :normal]

  # [op, [[shape, kind], ...], attrs, reference giving an Array of results]
  cases = [
    [:relu, [[[3, 4], :normal]], {}, ->(_bk, x) { [x.relu] }],
    [:relu_grad, [[[3, 4], :normal], [[3, 4], :normal]], {},
      lambda do |_bk, g, x|
        x = Maurograd::Tensor.new(x.data, requires_grad: true, backend: x.backend)
        x.relu.backward(g.data)
        [x.grad]
      end],
    [:tanh_grad, [[[3, 4], :normal], [[3, 4], :normal]], {}, ->(_bk, g, y) { [g * (1.0 - (y * y))] }],
    [:logistic_grad, [[[3, 4], :normal], [[3, 4], :normal]], {}, ->(_bk, g, y) { [g * y * (1.0 - y)] }],
    [:logsumexp, [[[2, 3, 4], :normal]], {}, ->(_bk, x) { [x.logsumexp] }],
    [:logsumexp, [[[2, 3, 4], :normal]], {axes: [0, 2], keepdims: true}, ->(_bk, x) { [x.logsumexp(axis: [0, 2], keepdims: true)] }],
    [:logsumexp, [[[2, 3, 4], :normal]], {axes: -1}, ->(_bk, x) { [x.logsumexp(axis: -1)] }],
    [:log_softmax, [[[3, 5], :normal]], {}, ->(_bk, x) { [x.log_softmax] }],
    [:log_softmax, [[[3, 5, 2], :normal]], {axis: 1}, ->(_bk, x) { [x.log_softmax(axis: 1)] }],
    [:batchnorm2d, [image, channels, channels], {eps: 1e-3}, norm.call(false, &batchnorm)],
    [:batchnorm2d_grad, [image, image, channels], {eps: 1e-3}, norm.call(true, &batchnorm)],
    [:batchnorm2d_statistics, [image], {}, lambda do |bk, x|
      # The layer's running statistics after one batch.
      bn = Maurograd::Layers::BatchNorm2D.new(x.shape[1], momentum: 1.0).to(bk.backend_name)
      float64!(bn) if x.dtype == :f64
      bn.call(x)
      [bn.running_mean, bn.running_var].map { |s| Maurograd::Tensor.new(s, backend: bk.backend_name) }
    end],
    [:group_norm, [image, channels, channels], {groups: 2, eps: 1e-3}, norm.call(false, &group_norm)],
    [:group_norm_grad, [image, image, channels], {groups: 2, eps: 1e-3}, norm.call(true, &group_norm)],
    [:group_norm, [[[2, 4, 6], :normal], channels, channels], {groups: 2, eps: 1e-3}, norm.call(false, &group_norm)]
  ]

  cases.each_with_index do |(name, inputs, attrs, _), i|
    it "#{name} #{attrs.inspect unless attrs.empty?}: the CPU's f32 kernel equals the decomposition".squeeze(" ") do
      arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f32, (100 * i) + j) }
      native = run_ir_all(:cpu, name, arrays, attrs)
      decomposed = run_ir_all(:cpu, name, arrays, attrs, decomposed: true)
      native.zip(decomposed).each { |n, d| expect(rel_err(d, n)).to be <= 2e-6 }
    end
  end

  {"cpu f32" => [:cpu, :f32, 1e-5], "cpu f64" => [:cpu, :f64, 1e-5], "ruby f32" => [:ruby, :f32, 1e-5], "ruby f64" => [:ruby, :f64, 1e-5], "mlx f32" => [:mlx, :f32, 1e-5]}.each do |config, (backend, dtype, tol)|
    cases.each_with_index do |(name, inputs, attrs, reference), i|
      it "#{name} #{attrs.inspect unless attrs.empty?} on #{config} equals the eager engine".squeeze(" ") do
        skip_unless_backend(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dtype, (100 * i) + j) }
        bk = Maurograd::Backends.fetch(backend)
        want = reference.call(bk, *arrays.map { |a| Maurograd::Tensor.new(a, backend: backend) })
        got = run_ir_all(backend, name, arrays, attrs)
        expect(got.size).to be == want.size
        got.zip(want).each { |g, w| expect(rel_err(g, w)).to be <= tol }
      end
    end
  end
end
