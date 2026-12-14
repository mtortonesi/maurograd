# Baseline timings of Maurograd as a whole, to compare against while its
# internals change: per-op eager overhead, and whole training steps of
# small and mid-sized networks, on every available backend.
#
#   bundle exec ruby bench/bench_baseline.rb
#
# Environment variables:
#
#   BACKENDS=cpu,mlx   the backends to time (default: cpu, plus mlx if it loads)
#   ONLY=ops,mlp       the benchmarks to run (default: all of ops, mlp, lenet, unet)
#   DGM=path/to/lib    maurograd-dgm's lib/ folder, for the unet benchmark
#                      (default: ../maurograd-dgm/lib, skipped if missing)
#   OUT=file.json      also write the results there, as JSON
#
# Data is synthetic (seeded random tensors), so nothing needs downloading.
# Every timed step ends by reading the loss (Tensor#item), which on lazy
# backends (MLX) waits for the computation to finish.

$LOAD_PATH.unshift(File.expand_path("../lib", __dir__))
require "maurograd"
require "json"
require "time"

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)

# Median time of `iters` calls of the block, after `warmup` untimed ones,
# in milliseconds.
def time_ms(warmup:, iters:)
  warmup.times { yield }
  samples = Array.new(iters) do
    t0 = now
    yield
    (now - t0) * 1000.0
  end
  samples.sort[samples.size / 2]
end

# Per-op eager overhead: a long chain of elementwise ops on tiny tensors,
# forward and backward, so the time is almost all Ruby-side dispatch and
# graph bookkeeping rather than arithmetic.
def bench_ops(backend)
  links = 100
  ops = links * 3 + 1 # mul, add, tanh per link, plus the final sum
  x = Maurograd::Tensor.new(Numo::SFloat.new(8, 8).rand, requires_grad: true, backend: backend)
  w = Maurograd::Tensor.new(Numo::SFloat.new(8, 8).rand, requires_grad: true, backend: backend)
  b = Maurograd::Tensor.new(Numo::SFloat.new(8, 8).rand, requires_grad: true, backend: backend)

  forward = -> { (1..links).reduce(x) { |y, _| ((y * w) + b).tanh }.sum }

  fwd = time_ms(warmup: 5, iters: 30) { forward.call.item }
  step = time_ms(warmup: 5, iters: 30) do
    [x, w, b].each(&:zero_grad)
    loss = forward.call
    loss.backward
    backend_of(backend).eval([x.grad, w.grad, b.grad])
    loss.item
  end
  {fwd_us_per_op: fwd * 1000.0 / ops, fwd_bwd_us_per_op: step * 1000.0 / ops}
end

# One training step (forward, loss, backward, optimizer step) of `model`
# on a fixed synthetic batch.
def bench_training_step(backend, model, x, y, optimizer, loss_fn, warmup:, iters:)
  model.to(backend)
  model.train
  xt = Maurograd::Tensor.new(x, backend: backend)
  yt = Maurograd::Tensor.new(y, backend: backend)
  ms = time_ms(warmup: warmup, iters: iters) do
    optimizer.zero_grad
    loss = loss_fn.call(model.forward(xt), yt)
    loss.backward
    optimizer.step
    loss.item
  end
  {step_ms: ms}
end

def bench_mlp(backend)
  Maurograd.seed!(1)
  model = Maurograd::Layers::Sequential.new(
    Maurograd::Layers::Linear.new(784, 256), Maurograd::Layers::ReLU.new,
    Maurograd::Layers::Linear.new(256, 256), Maurograd::Layers::ReLU.new,
    Maurograd::Layers::Linear.new(256, 10)
  )
  model.to(backend)
  optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3)
  x = Numo::SFloat.new(128, 784).rand
  y = Numo::Int32.cast(Numo::SFloat.new(128).rand * 10)
  bench_training_step(backend, model, x, y, optimizer,
    ->(logits, t) { Maurograd::Losses::CrossEntropyWithLogits.apply(logits, t) }, warmup: 5, iters: 30)
end

# LeNet-5, as in examples/mnist.rb.
def bench_lenet(backend)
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
  model.to(backend)
  optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.01)
  x = Numo::SFloat.new(128, 1, 28, 28).rand
  y = Numo::Int32.cast(Numo::SFloat.new(128).rand * 10)
  bench_training_step(backend, model, x, y, optimizer,
    ->(logits, t) { Maurograd::Losses::CrossEntropyWithLogits.apply(logits, t) }, warmup: 3, iters: 15)
end

# maurograd-dgm's DDPM training step: UNet 32/64/128 on a batch of 128
# 28x28 images, as in its examples/diffusion_mnist.rb.
def bench_unet(backend)
  Maurograd.seed!(3)
  unet = Maurograd::DGM::Networks::UNet.new(in_channels: 1, channels: [32, 64, 128])
  model = Maurograd::DGM::DDPM.new(unet, shape: [1, 28, 28])
  model.to(backend)
  model.train
  optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 2e-4)
  x = Maurograd::Tensor.new((Numo::SFloat.new(128, 1, 28, 28).rand * 2) - 1, backend: backend)
  cpu = backend == :cpu
  ms = time_ms(warmup: cpu ? 1 : 3, iters: cpu ? 3 : 10) do
    optimizer.zero_grad
    loss = model.forward(x)
    loss.backward
    optimizer.step
    loss.item
  end
  {step_ms: ms}
end

def backend_of(name) = Maurograd::Backends.fetch(name)

backends =
  if ENV["BACKENDS"]
    ENV["BACKENDS"].split(",").map(&:to_sym)
  else
    begin
      backend_of(:mlx)
      %i[cpu mlx]
    rescue LoadError
      %i[cpu]
    end
  end

benchmarks = ENV.fetch("ONLY", "ops,mlp,lenet,unet").split(",")

if benchmarks.include?("unet")
  dgm = ENV.fetch("DGM", File.expand_path("../../maurograd-dgm/lib", __dir__))
  begin
    $LOAD_PATH.unshift(dgm)
    require "maurograd/dgm"
  rescue LoadError
    warn "unet: skipped, maurograd-dgm not found at #{dgm} (set DGM=path/to/maurograd-dgm/lib)"
    benchmarks.delete("unet")
  end
end

git = `git -C #{__dir__} rev-parse --short HEAD 2>/dev/null`.strip
results = {git: git, ruby: RUBY_DESCRIPTION, time: Time.now.utc.iso8601, results: {}}

benchmarks.each do |name|
  backends.each do |backend|
    r = send(:"bench_#{name}", backend)
    results[:results]["#{name}/#{backend}"] = r
    puts format("%-12s %s", "#{name}/#{backend}", r.map { |k, v| "#{k}=#{v.round(2)}" }.join("  "))
  end
end

File.write(ENV["OUT"], JSON.pretty_generate(results)) if ENV["OUT"]
