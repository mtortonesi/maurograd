# The workloads bench_baseline.rb and ab.rb time. Each is a step to repeat
# (one training step, a forward and backward pass, a sampling run), built
# on the backend given, ending in a read of its result (Tensor#item), which
# on lazy backends (MLX) waits for the computation.
#
# ab.rb runs them against other versions of Maurograd too, so they use only
# its long-standing public API (layers, losses, optimizers, Tensor methods),
# nothing added since 0.3.0.
#
# Data is synthetic (seeded random tensors), so nothing needs downloading.
# It is drawn with Numo, a development dependency since 0.4.
require "numo/narray"

module BenchWorkloads
  # name => [description, needs maurograd-dgm, warmup steps, timed steps]
  # (the step counts are defaults for one run, on the CPU; enough steps for
  # the process's warm-up, the heap's growth above all, not to dominate)
  CATALOG = {
    "ops" => ["a chain of 301 tiny elementwise ops (8x8), forward and backward: per-op overhead", false, 5, 30],
    "ops_fwd" => ["the same chain, forward only", false, 5, 30],
    "mlp" => ["MLP 784-256-256-10, batch 128, Adam, cross-entropy: one training step", false, 5, 30],
    "lenet" => ["LeNet-5, batch 128 of 28x28, SGD, cross-entropy: one training step", false, 3, 15],
    "toy2d" => ["flow matching on 2D toy data: TimeMLP 64x3, batch 256, Adam: one training step", true, 5, 30],
    "toy2d_sample" => ["sampling 256 points from that model, 20 Heun steps, no grad", true, 3, 30],
    "unet" => ["DDPM UNet 32/64/128, batch 128 of 28x28, Adam: one training step", true, 1, 3]
  }.freeze

  module_function

  # Loads maurograd-dgm, for the workloads that need it.
  #
  # @param dir [String] maurograd-dgm's lib/ folder
  # @return [Boolean] whether it loaded
  def load_dgm(dir = ENV.fetch("DGM", File.expand_path("../../maurograd-dgm/lib", __dir__)))
    $LOAD_PATH.unshift(dir) unless $LOAD_PATH.include?(dir)
    require "maurograd/dgm"
    true
  rescue LoadError
    false
  end

  # @param name [String] a CATALOG key
  # @param backend [Symbol]
  # @return [Proc] one step, ready to repeat (its setup already done)
  def step(name, backend)
    raise ArgumentError, "unknown workload #{name} (#{CATALOG.keys.join(", ")})" unless CATALOG.key?(name)

    send(:"#{name}_step", backend)
  end

  def ops_step(backend)
    x, w, b = Array.new(3) { Maurograd::Tensor.new(Numo::SFloat.new(8, 8).rand, requires_grad: true, backend: backend) }
    lambda do
      [x, w, b].each(&:zero_grad)
      loss = (1..100).reduce(x) { |y, _| ((y * w) + b).tanh }.sum
      loss.backward
      Maurograd::Backends.fetch(backend).eval([x.grad, w.grad, b.grad])
      loss.item
    end
  end

  def ops_fwd_step(backend)
    x, w, b = Array.new(3) { Maurograd::Tensor.new(Numo::SFloat.new(8, 8).rand, requires_grad: true, backend: backend) }
    -> { (1..100).reduce(x) { |y, _| ((y * w) + b).tanh }.sum.item }
  end

  def mlp_step(backend)
    Maurograd.seed!(1)
    model = Maurograd::Layers::Sequential.new(
      Maurograd::Layers::Linear.new(784, 256), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(256, 256), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(256, 10)
    )
    x = Numo::SFloat.new(128, 784).rand
    y = Numo::Int32.cast(Numo::SFloat.new(128).rand * 10)
    training_step(backend, model, :adam, x, y) { |logits, t| Maurograd::Losses::CrossEntropyWithLogits.apply(logits, t) }
  end

  # LeNet-5, as in examples/mnist.rb.
  def lenet_step(backend)
    Maurograd.seed!(2)
    model = Maurograd::Layers::Sequential.new(
      Maurograd::Layers::Conv2D.new(1, 6, 5, padding: 2), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::MaxPool2D.new(2, stride: 2),
      Maurograd::Layers::Conv2D.new(6, 16, 5), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::MaxPool2D.new(2, stride: 2),
      Maurograd::Layers::Flatten.new,
      Maurograd::Layers::Linear.new(16 * 5 * 5, 120), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(120, 84), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(84, 10)
    )
    x = Numo::SFloat.new(128, 1, 28, 28).rand
    y = Numo::Int32.cast(Numo::SFloat.new(128).rand * 10)
    training_step(backend, model, :sgd, x, y) { |logits, t| Maurograd::Losses::CrossEntropyWithLogits.apply(logits, t) }
  end

  # maurograd-dgm's flow matching on a mixture of 4 Gaussians, as in its
  # tests: small tensors ([256, 2] data, 64 units), where per-op overhead
  # dominates, as in most of its 2D examples.
  def toy2d_model(backend)
    Maurograd.seed!(4)
    dgm = Maurograd::DGM
    model = dgm::FlowMatching.new(dgm::Networks::TimeMLP.new(2, hidden: 64, depth: 3, time_scale: 1000), shape: [2])
    model.to(backend)
    model
  end

  def toy2d_step(backend)
    model = toy2d_model(backend)
    model.train
    optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 3e-3)
    data = Maurograd::DGM::Datasets::Toy2D.gaussians(256, modes: 4, radius: 2.0, std: 0.2, seed: 1)
    x = Maurograd::Tensor.new(data, backend: backend)
    lambda do
      optimizer.zero_grad
      loss = model.forward(x)
      loss.backward
      optimizer.step
      loss.item
    end
  end

  def toy2d_sample_step(backend)
    model = toy2d_model(backend)
    model.eval
    -> { model.sample(256, steps: 20).sum.item }
  end

  # maurograd-dgm's DDPM training step: UNet 32/64/128 on a batch of 128
  # 28x28 images, as in its examples/diffusion_mnist.rb.
  def unet_step(backend)
    Maurograd.seed!(3)
    dgm = Maurograd::DGM
    model = dgm::DDPM.new(dgm::Networks::UNet.new(in_channels: 1, channels: [32, 64, 128]), shape: [1, 28, 28])
    model.to(backend)
    model.train
    optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 2e-4)
    x = Maurograd::Tensor.new((Numo::SFloat.new(128, 1, 28, 28).rand * 2) - 1, backend: backend)
    lambda do
      optimizer.zero_grad
      loss = model.forward(x)
      loss.backward
      optimizer.step
      loss.item
    end
  end

  def training_step(backend, model, optimizer, x, y)
    model.to(backend)
    model.train
    optimizer = (optimizer == :adam) ? Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3) : Maurograd::Optim::SGD.new(model.parameters, lr: 0.01)
    xt = Maurograd::Tensor.new(x, backend: backend)
    yt = Maurograd::Tensor.new(y, backend: backend)
    lambda do
      optimizer.zero_grad
      loss = yield(model.forward(xt), yt)
      loss.backward
      optimizer.step
      loss.item
    end
  end

  # Times of `steps` calls of the step after `warmup` untimed ones, in
  # milliseconds.
  #
  # @return [Array<Float>]
  def time_steps(step, warmup:, steps:)
    warmup.times { step.call }
    Array.new(steps) do
      t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      step.call
      (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0
    end
  end
end
