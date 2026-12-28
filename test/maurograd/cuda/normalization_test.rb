require "maurograd"
require "ir_kernel_check"
require "cuda_tests"

# Batch and group normalization on the GPU, against the CPU's kernels.
describe "CUDA normalization" do
  include IRKernelCheck
  include CUDATests

  def kernels = cuda::Kernels

  def lib = Maurograd::CUDA

  def normals(shape, seed, dtype) = Maurograd::CPU::Generator.new(seed).normal(shape, dtype)

  def expect_close(got, want, tolerance)
    Array(got).zip(Array(want)) do |y, w|
      y = y.to_host
      expect([y.dtype, y.shape]).to be == [w.dtype, w.shape]
      expect(rel_err(y, w)).to be < tolerance unless w.size.zero?
    end
  end

  # The function of x that decomposes batchnorm2d_statistics.
  def statistics(shape, dtype)
    ir = Maurograd::IR
    ir.decompose(ir::Builder.function(:f, x: ir.public_send(dtype, *shape)) { |b, x| b.batchnorm2d_statistics(x) })
  end

  # The op and its gradient, from x and from what _saving kept, against the
  # CPU's.
  def check(op, x, *attrs, tolerance:)
    c = x.shape[1]
    g, gamma, beta = [x.shape, [c], [c]].each_with_index.map { |shape, i| normals(shape, 2 + i, x.dtype) }
    dx, dg, dgamma, dbeta = [x, g, gamma, beta].map { |a| cuda.from(a) }
    y, saved = kernels.public_send(:"#{op}_saving", dx, dgamma, dbeta, *attrs, 1e-5)
    expect_close([y], [cpu::Kernels.public_send(op, x, gamma, beta, *attrs, 1e-5)], tolerance)
    expect(bits(kernels.public_send(op, dx, dgamma, dbeta, *attrs, 1e-5).to_host)).to be == bits(y.to_host)

    grads = kernels.public_send(:"#{op}_grad", dg, dx, dgamma, *attrs, 1e-5)
    expect_close(grads, cpu::Kernels.public_send(:"#{op}_grad", g, x, gamma, *attrs, 1e-5), tolerance)
    using = kernels.public_send(:"#{op}_grad_using", saved, dg, dx, dgamma, *attrs, 1e-5)
    expect(using.map { |a| bits(a.to_host) }).to be == grads.map { |a| bits(a.to_host) }
  end

  # One element per group, one chunk, several, and more channels, samples
  # or cells than a block has threads.
  images = [[2, 4, 3, 5], [1, 1, 1, 1], [3, 2, 1, 1], [2, 4, 80, 90], [300, 2, 3, 3], [2, 600, 2, 2], [64, 8, 28, 28], [1, 2, 300, 301]]

  %i[f32 f64].each do |dtype|
    tolerance = (dtype == :f32) ? 2e-6 : 1e-13

    images.each do |shape|
      it "batch normalizes #{dtype}#{shape}, and back" do
        check(:batchnorm2d, normals(shape, 1, dtype), tolerance: tolerance)
      end
    end

    (images + [[4, 6], [3, 6, 7], [2, 4, 3, 4, 5]]).each do |shape|
      [1, 2, shape[1]].uniq.select { |groups| (shape[1] % groups).zero? }.each do |groups|
        it "group normalizes #{dtype}#{shape} in #{groups}, and back" do
          check(:group_norm, normals(shape, 1, dtype), groups, tolerance: tolerance)
        end
      end
    end
  end

  it "keeps its precision for a mean large beside the deviations" do
    x = normals([4, 4, 70, 70], 1, :f64) + 1e6
    centered = x - 1e6 # exact, and normalized alike
    g = normals(x.shape, 2, :f64)
    one = Maurograd::CPU.full([4], 1, :f64)
    [[:batchnorm2d_grad], [:group_norm_grad, 2]].each do |op, *groups|
      got = kernels.public_send(op, *[g, x, one].map { |a| cuda.from(a) }, *groups, 1e-5)
      expect_close(got, cpu::Kernels.public_send(op, g, centered, one, *groups, 1e-5), 1e-9)
    end
  end

  %i[f32 f64].each do |dtype|
    (images - [[1, 1, 1, 1]]).each do |shape|
      it "gives #{dtype}#{shape}'s running statistics, alone and from batchnorm2d" do
        x = normals(shape, 1, dtype) + 0.5
        dx = cuda.from(x)
        got = kernels.batchnorm2d_statistics(dx)
        want = Maurograd::IR::Interpreter.run(statistics(shape, dtype), [x], backend: cpu)
        expect_close(got, want, (dtype == :f32) ? 1e-6 : 1e-13)

        one = lib.full([shape[1]], 1, dtype)
        _, saved = kernels.batchnorm2d_saving(dx, one, one, 1e-5)
        using = kernels.batchnorm2d_statistics_using(saved, dx)
        expect(using.map { |a| bits(a.to_host) }).to be == got.map { |a| bits(a.to_host) }
        # Releasing them leaves the gradient's.
        lib.release(*using)
        expect(kernels.batchnorm2d_grad_using(saved, dx, dx, one, 1e-5).size).to be == 3
        expect(kernels.batchnorm2d_statistics_using(saved, dx + 1)).to be_nil
      end
    end
  end

  it "gives a single element's variance as 0, and an empty batch's mean as NaN" do
    mean, variance = kernels.batchnorm2d_statistics(lib.full([1, 2, 1, 1], 3, :f32))
    expect([mean.to_host.to_a, variance.to_host.to_a]).to be == [[3.0, 3.0], [0.0, 0.0]]
    mean, variance = kernels.batchnorm2d_statistics(lib.full([0, 2, 1, 1], 3, :f32))
    expect([mean.to_host.to_a.map(&:nan?), variance.to_host.to_a]).to be == [[true, true], [0.0, 0.0]]
  end

  it "computes a training step's statistics once, eager and compiled" do
    calls = []
    original = lib::Normalization.method(:statistics)
    lib::Normalization.define_singleton_method(:statistics) { |*args| original.call(*args).tap { calls << args.first.shape } }
    run = lambda do |compiled|
      norm = Maurograd::Layers::BatchNorm2D.new(3).to(:cuda)
      x = Maurograd::Tensor.new(cuda.from(normals([2, 3, 4, 4], 1, :f32)), backend: :cuda)
      step = lambda do |a|
        norm.gamma.zero_grad
        norm.beta.zero_grad
        y = norm.call(a)
        (y * y * y).sum.backward
        y.sum
      end
      step = Maurograd.compile(norm, &step) if compiled
      step.call(x)
      calls.clear
      step.call(x)
      expect(calls).to be == [[2, 3, 4, 4]]
      [norm.running_mean, norm.running_var, norm.gamma.grad].map { |a| bits(a.to_host) }
    end
    expect(run.call(true)).to be == run.call(false)
  ensure
    lib::Normalization.define_singleton_method(:statistics, original) if original
  end

  it "writes nothing past its results" do
    # Threads come in blocks of 256: some have no element. Results go in
    # the gaps between arrays that must stay as they are.
    shape = [2, 3, 8, 8]
    g, x = [1, 2].map { |seed| cuda.from(normals(shape, seed, :f32)) }
    one = lib.full([3], 1, :f32)
    around = Array.new(64) { lib.full(shape, 7, :f32) }
    lib.release(*around.select.with_index { |_, i| i.odd? })
    kept = around.select.with_index { |_, i| i.even? }
    results = Array.new(8) do
      [kernels.batchnorm2d(x, one, one, 1e-5), kernels.group_norm(x, one, one, 3, 1e-5),
        kernels.batchnorm2d_grad(g, x, one, 1e-5), kernels.group_norm_grad(g, x, one, 3, 1e-5)]
    end
    expect(kept.map { |a| a.to_host.to_a.flatten.uniq }.uniq).to be == [[7.0]]
    expect(results.map { |r| r.flatten.map { |a| bits(a.to_host) } }.uniq.size).to be == 1
  end

  it "takes views" do
    x, g = [1, 2].map { |seed| lib.transpose(cuda.from(normals([5, 3, 4, 2], seed, :f32)), [3, 2, 0, 1]) }
    gamma = lib.broadcast_to(lib.full([1], 2, :f32), [4])
    copies = [g, x, gamma].map { |a| cuda.from(a.to_host) }
    run = ->(list) { kernels.batchnorm2d_grad(*list, 1e-5) + kernels.group_norm_grad(*list, 2, 1e-5) }
    expect(run.call([g, x, gamma]).map { |a| bits(a.to_host) }).to be == run.call(copies).map { |a| bits(a.to_host) }
  end

  it "gives NaN for a group with a NaN or an infinity, and only for it" do
    [Float::NAN, Float::INFINITY].each do |bad|
      x = cuda.from(Maurograd::CPU.array([[[[1.0, bad]], [[1.0, 2.0]]]], :f32))
      one = lib.full([2], 1, :f32)
      [kernels.batchnorm2d(x, one, one, 1e-5), kernels.group_norm(x, one, one, 2, 1e-5)].each do |y|
        expect(y.to_host.to_a.flatten.map(&:nan?)).to be == [true, true, false, false]
      end
    end
  end

  it "takes empty batches" do
    x = lib.full([0, 4, 3, 3], 0, :f32)
    one = lib.full([4], 1, :f32)
    expect(kernels.batchnorm2d(x, one, one, 1e-5).shape).to be == [0, 4, 3, 3]
    expect(kernels.group_norm(x, one, one, 2, 1e-5).shape).to be == [0, 4, 3, 3]
    [kernels.batchnorm2d_grad(x, x, one, 1e-5), kernels.group_norm_grad(x, x, one, 2, 1e-5)].each do |dx, dgamma, dbeta|
      expect(dx.shape).to be == [0, 4, 3, 3]
      expect([dgamma, dbeta].map { |a| a.to_host.to_a }).to be == [[0.0] * 4] * 2
    end
  end

  it "declines what was kept for another input or other attributes" do
    x = cuda.from(normals([2, 4, 3, 3], 1, :f32))
    one = lib.full([4], 1, :f32)
    y, saved = kernels.batchnorm2d_saving(x, one, one, 1e-5)
    expect(kernels.batchnorm2d_grad_using(saved, y, x + 1, one, 1e-5)).to be_nil
    expect(kernels.batchnorm2d_grad_using(saved, y, x, one, 1e-3)).to be_nil
    y, saved = kernels.group_norm_saving(x, one, one, 2, 1e-5)
    expect(kernels.group_norm_grad_using(saved, y, x + 1, one, 2, 1e-5)).to be_nil
    expect(kernels.group_norm_grad_using(saved, y, x, one, 4, 1e-5)).to be_nil
    expect(kernels.group_norm_grad_using(saved, y, x, one, 2, 1e-3)).to be_nil
    expect(kernels.release_saved(saved)).to be_nil
    expect { saved[:statistics].first.to_host }.to raise_exception(lib::Error, message: be =~ /was released/)
  end

  it "rejects operands that don't go together" do
    x = lib.full([2, 4, 3, 3], 1, :f32)
    one = lib.full([4], 1, :f32)
    rejects = ->(message, &block) { expect(&block).to raise_exception(ArgumentError, message: be =~ message) }
    rejects.call(/gamma must be/) { kernels.batchnorm2d(x, lib.full([3], 1, :f32), one, 1e-5) }
    rejects.call(/beta must be/) { kernels.group_norm(x, one, lib.full([4], 1, :f64), 2, 1e-5) }
    rejects.call(/do not split/) { kernels.group_norm(x, one, one, 3, 1e-5) }
    rejects.call(/g should have/) { kernels.batchnorm2d_grad(one, x, one, 1e-5) }
    rejects.call(/f32 or f64/) { kernels.batchnorm2d(kernels.cast(x, :i32), one, one, 1e-5) }
    rejects.call(/\[N, C, ...\]/) { kernels.group_norm(one, one, one, 2, 1e-5) }
  end
end
