require "ir_kernel_check"

# Kernels' side data (Autograd::Node#saved): an op's `<op>_saving` kernel
# keeps what its gradient's `<op>_using` kernel needs (the CPU
# convolution's planes, pooling's argmax, normalization's statistics), so
# that backward doesn't recompute it. The results are checked against
# IR.vjp in eager/autograd_test; here, that the side data is used, and
# only where it applies.
describe "Eager kernels' side data" do
  include IRKernelCheck

  # An emitter on a copy of the backend whose kernels log their calls.
  def logging(backend, names)
    calls = []
    kernels = backend.ir_kernels.clone
    names.each do |name|
      original = kernels.method(name)
      kernels.define_singleton_method(name) do |*args|
        calls << name
        original.call(*args)
      end
    end
    copy = backend.dup
    copy.define_singleton_method(:ir_kernels) { kernels }
    [Maurograd::Eager::Emitter.new(copy), copy, calls]
  end

  def param(values, backend) = Maurograd::Tensor.new(values, requires_grad: true, backend: backend)

  def data(values, backend) = Maurograd::Tensor.new(values, backend: backend)

  let(:cpu_backend) { Maurograd::Backends::CPU }
  let(:kernels) { cpu_backend.ir_kernels }

  it "keeps the CPU convolution's planes for the weight gradient" do
    names = %i[conv2d conv2d_saving conv2d_weight_grad conv2d_weight_grad_using]
    em, backend, calls = logging(cpu_backend, names)
    x = data(Numo::SFloat.new(2, 3, 6, 6).rand_norm, backend)
    w = param(Numo::SFloat.new(4, 3, 3, 3).rand_norm, backend)
    y = em.conv2d(x, w, stride: 2, padding: 1)
    expect(y.creator.saved).to have_keys(:planes)

    em.reduce_sum(y).backward
    expect(calls).to be == %i[conv2d_saving conv2d_weight_grad_using]
    want = kernels.conv2d_weight_grad(x.data, cpu(Numo::SFloat.ones(2, 4, 3, 3)), [3, 3], 2, 1)
    expect((numo(w.grad) - numo(want)).abs.max).to be < 1e-5
  end

  it "runs the plain kernel when no gradient is recorded" do
    em, backend, calls = logging(cpu_backend, %i[conv2d conv2d_saving maxpool2d maxpool2d_saving])
    x = data(Numo::SFloat.new(1, 2, 4, 4).rand_norm, backend)
    w = data(Numo::SFloat.new(2, 2, 3, 3).rand_norm, backend)
    em.maxpool2d(em.conv2d(x, w), kernel: [2, 2], stride: 2)
    Maurograd.no_grad { em.conv2d(x, param(w.data, backend)) }
    expect(calls).to be == %i[conv2d maxpool2d conv2d]
  end

  it "keeps max pooling's argmax for its gradient" do
    em, backend, calls = logging(cpu_backend, %i[maxpool2d maxpool2d_saving maxpool2d_grad maxpool2d_grad_using])
    x = param(Numo::SFloat.new(2, 3, 7, 7).rand_norm, backend)
    em.reduce_sum(em.maxpool2d(x, kernel: [3, 3], stride: 2, padding: 1)).backward
    expect(calls).to be == %i[maxpool2d_saving maxpool2d_grad_using]
    expect(x.grad).to be == kernels.maxpool2d_grad(cpu(Numo::SFloat.ones(2, 3, 4, 4)), x.data, [3, 3], 2, 1)
  end

  it "keeps the normalizations' statistics for their gradients" do
    names = %i[batchnorm2d_saving batchnorm2d_grad batchnorm2d_grad_using group_norm_saving group_norm_grad group_norm_grad_using]
    em, backend, calls = logging(cpu_backend, names)
    x = param(Numo::SFloat.new(2, 4, 3, 3).rand_norm, backend)
    gamma = param(Numo::SFloat.new(4).rand_norm, backend)
    beta = param(Numo::SFloat.new(4).rand_norm, backend)
    g = data(Numo::SFloat.new(2, 4, 3, 3).rand_norm, backend)
    em.reduce_sum(em.mul(em.batchnorm2d(x, gamma, beta), g)).backward
    em.reduce_sum(em.mul(em.group_norm(x, gamma, beta, groups: 2), g)).backward
    expect(calls).to be == %i[batchnorm2d_saving batchnorm2d_grad_using group_norm_saving group_norm_grad_using]
  end

  %i[cpu mlx].each do |name|
    it "takes BatchNorm2D's running statistics from what its kernel kept, where it kept something, on #{name}" do
      skip_unless_backend(name)
      # A copy of the backend, as the backend's own emitter keeps the
      # kernels it has already called.
      _, backend, calls = logging(Maurograd::Backends.fetch(name), %i[batchnorm2d_statistics batchnorm2d_statistics_using])
      x = data(Numo::SFloat.new(4, 3, 5, 5).rand_norm, backend)
      statistics = [true, false].map do |grad|
        bn = Maurograd::Layers::BatchNorm2D.new(3).to(backend)
        grad ? bn.call(x) : Maurograd.no_grad { bn.call(x) }
        [bn.running_mean, bn.running_var].map { |s| backend.to_host(s).to_binary }
      end
      expect(calls).to be == %i[batchnorm2d_statistics_using batchnorm2d_statistics]
      expect(statistics[0]).to be == statistics[1]
    end
  end

  it "gives MLX's batch statistics as batchnorm2d computes them, only for the same input" do
    skip_unless_backend(:mlx)
    mlx = Maurograd::Backends::MLX
    bits = ->(arrays) { arrays.map { |a| mlx.to_host(a).to_binary } }
    [[3, 4, 5, 2], [1, 2, 1, 1]].each do |shape|
      x = mlx.from((Numo::SFloat.new(*shape).rand_norm * 3) + 1)
      ones = mlx.ones([shape[1]])
      _, saved = mlx::Kernels.batchnorm2d_saving(x, ones, ones, 1e-5)
      alone = mlx::Kernels.batchnorm2d_statistics(x)
      expect(bits.call(mlx::Kernels.batchnorm2d_statistics_using(saved, x))).to be == bits.call(alone)
      expect(mlx::Kernels.batchnorm2d_statistics_using(saved, x + 1.0)).to be_nil
      want = kernels.batchnorm2d_statistics(mlx.to_host(x))
      alone.zip(want).each { |got, w| expect(rel_err(mlx.to_host(got), w)).to be <= 1e-5 }
    end
    mean, var = mlx::Kernels.batchnorm2d_statistics(mlx.zeros([0, 2, 3, 3])).map { |a| mlx.to_host(a).to_a }
    expect([mean.map(&:nan?), var]).to be == [[true, true], [0.0, 0.0]]
  end

  it "recomputes when the side data was kept for other operands or attributes" do
    x, other = Array.new(2) { cpu(Numo::SFloat.new(1, 2, 5, 5).rand_norm) }
    w = cpu(Numo::SFloat.new(3, 2, 3, 3).rand_norm)
    gamma_values = Numo::SFloat.new(2).rand_norm
    gamma, other_gamma = cpu(gamma_values), cpu(gamma_values) # equal, not the same
    beta = cpu(Numo::SFloat.new(2).rand_norm)
    g = cpu(Numo::SFloat.new(1, 3, 3, 3).rand_norm)

    _, conv = kernels.conv2d_saving(x, w, 1, 0)
    expect(kernels.conv2d_weight_grad_using(conv, other, g, [3, 3], 1, 0)).to be_nil
    expect(kernels.conv2d_weight_grad_using(conv, x, cpu(numo(g)[true, true, 0...1, 0...1]), [3, 3], 2, 0)).to be_nil
    expect(kernels.conv2d_weight_grad_using(conv, x, g, [3, 3], 1, 0)).to be == kernels.conv2d_weight_grad(x, g, [3, 3], 1, 0)

    _, pool = kernels.maxpool2d_saving(x, [2, 2], 2, 0)
    expect(kernels.maxpool2d_grad_using(pool, cpu(Numo::SFloat.ones(1, 2, 2, 2)), other, [2, 2], 2, 0)).to be_nil
    expect(kernels.maxpool2d_grad_using(pool, cpu(Numo::SFloat.ones(1, 2, 5, 5)), x, [1, 1], 1, 0)).to be_nil

    _, bn = kernels.batchnorm2d_saving(x, gamma, beta, 1e-5)
    expect(kernels.batchnorm2d_grad_using(bn, x, other, gamma, 1e-5)).to be_nil
    expect(kernels.batchnorm2d_grad_using(bn, x, x, other_gamma, 1e-5)).to be_nil
    expect(kernels.batchnorm2d_grad_using(bn, x, x, gamma, 1e-3)).to be_nil
    expect(kernels.batchnorm2d_statistics_using(bn, other)).to be_nil

    _, gn = kernels.group_norm_saving(x, gamma, beta, 2, 1e-5)
    expect(kernels.group_norm_grad_using(gn, x, other, gamma, 2, 1e-5)).to be_nil
    expect(kernels.group_norm_grad_using(gn, x, x, gamma, 1, 1e-5)).to be_nil
    expect(kernels.group_norm_grad_using(gn, x, x, other_gamma, 2, 1e-5)).to be_nil
  end

  it "offers side data to the kernels only within with_saved, then falls back to recomputing" do
    em, backend, calls = logging(cpu_backend, %i[maxpool2d_grad maxpool2d_grad_using])
    x, other = Array.new(2) { data(Numo::SFloat.new(1, 1, 4, 4).rand_norm, backend) }
    g = data(Numo::SFloat.ones(1, 1, 2, 2), backend)
    _, saved = kernels.maxpool2d_saving(x.data, [2, 2], 2, 0)

    want = kernels.maxpool2d_grad(g.data, other.data, [2, 2], 2, 0)
    got = em.with_saved(saved) { em.maxpool2d_grad(g, other, kernel: [2, 2], stride: 2) }
    expect(numo(got.data)).to be == want
    expect(calls).to be == %i[maxpool2d_grad_using maxpool2d_grad]

    calls.clear
    em.with_saved(saved) { em.maxpool2d_grad(g, x, kernel: [2, 2], stride: 2) }
    em.maxpool2d_grad(g, x, kernel: [2, 2], stride: 2)
    expect(calls).to be == %i[maxpool2d_grad_using maxpool2d_grad]
  end

  it "keeps side data in f64 too, giving the plain kernels' results" do
    x = cpu(Numo::DFloat.new(1, 2, 4, 4).rand_norm)
    w = cpu(Numo::DFloat.new(2, 2, 3, 3).rand_norm)
    ones, zeros = cpu(Numo::DFloat.ones(2)), cpu(Numo::DFloat.zeros(2))
    y, saved = kernels.conv2d_saving(x, w, 1, 0)
    expect(y).to be == kernels.conv2d(x, w, 1, 0)
    expect(saved[:planes].dtype).to be == :f64
    expect(kernels.maxpool2d_saving(x, [2, 2], 2, 0).first).to be == kernels.maxpool2d(x, [2, 2], 2, 0)
    expect(kernels.batchnorm2d_saving(x, ones, zeros, 1e-5).first).to be == kernels.batchnorm2d(x, ones, zeros, 1e-5)
    expect(kernels.group_norm_saving(x, ones, zeros, 1, 1e-5).first).to be == kernels.group_norm(x, ones, zeros, 1, 1e-5)
  end

  it "keeps MLX's pooling windows and normalization statistics too" do
    skip_unless_backend(:mlx)

    mlx = Maurograd::Backends.fetch(:mlx)
    names = %i[maxpool2d_saving maxpool2d_grad maxpool2d_grad_using batchnorm2d_saving batchnorm2d_grad batchnorm2d_grad_using]
    em, backend, calls = logging(mlx, names)
    x = param(Numo::SFloat.new(2, 3, 4, 4).rand_norm, backend)
    gamma = param(Numo::SFloat.new(3).rand_norm, backend)
    beta = param(Numo::SFloat.new(3).rand_norm, backend)
    em.reduce_sum(em.maxpool2d(em.batchnorm2d(x, gamma, beta), kernel: [2, 2], stride: 2)).backward
    expect(calls).to be == %i[batchnorm2d_saving maxpool2d_saving maxpool2d_grad_using batchnorm2d_grad_using]
  end
end
