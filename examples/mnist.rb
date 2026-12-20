#!/usr/bin/env ruby
# LeNet-5 on MNIST.
#
#   bundle exec ruby examples/mnist.rb [--compile] [--epochs N] [--profile]
#
# With --compile, the training step (forward, backward and the optimizer's
# update) and the evaluation's forward pass run compiled
# (Maurograd.compile), with the same results as eager mode. With
# --profile, the first epoch runs under StackProf, which writes
# stackprof.dump. (On macOS, where the CPU backend's matrix products run
# on Accelerate, StackProf's timer signals can hang them: seen with
# Ruby 4.0 and StackProf 0.2.28 on an M5.)
$LOAD_PATH.unshift File.expand_path("../lib", __dir__)
require "maurograd"
require "optparse"

root = "data"
epochs = 5
batch_size = 64
seed = 1
compile = false
profile = false
OptionParser.new do |o|
  o.on("--compile", "compile the training step and the evaluation") { compile = true }
  o.on("--epochs N", Integer) { |v| epochs = v }
  o.on("--profile", "profile the first epoch with StackProf") { profile = true }
end.parse!
require "stackprof" if profile

Maurograd.seed!(seed)

# Download (idempotent) and load.
Maurograd::Datasets::MNIST.download(root: root)
x_train, y_train = Maurograd::Datasets::MNIST.load(root: root, split: :train, normalize: true)
x_test, y_test = Maurograd::Datasets::MNIST.load(root: root, split: :test, normalize: true)

model = Maurograd::Layers::Sequential.new(
  Maurograd::Layers::Conv2D.new(1, 6, 5, padding: 2),
  Maurograd::Layers::ReLU.new,
  Maurograd::Layers::MaxPool2D.new(2, stride: 2),
  Maurograd::Layers::Conv2D.new(6, 16, 5),
  Maurograd::Layers::ReLU.new,
  Maurograd::Layers::MaxPool2D.new(2, stride: 2),
  Maurograd::Layers::Flatten.new,
  Maurograd::Layers::Linear.new(16 * 5 * 5, 120),
  Maurograd::Layers::ReLU.new,
  Maurograd::Layers::Linear.new(120, 84),
  Maurograd::Layers::ReLU.new,
  Maurograd::Layers::Linear.new(84, 10)
)

optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.01)

# One training step, returning the loss. Compiled, it traces the code on
# its first calls (once for each shape of batch, and once more before the
# parameters have gradients) and then runs the trace.
train_step = lambda do |x, y|
  optimizer.zero_grad
  logits = model.forward(x)
  loss = Maurograd::Losses::CrossEntropyWithLogits.apply(logits, y)
  loss.backward
  optimizer.step
  loss
end
train_step = Maurograd.compile(model, optimizer, &train_step) if compile
predict = compile ? Maurograd.compile(model) : model.method(:forward)

def train_epoch(model, train_step, x, y, batch_size:, seed:, epoch:, profile:)
  model.train
  loader = Maurograd::Datasets::Batching.batches(
    x, y,
    batch_size: batch_size,
    shuffle: true,
    seed: seed # seed + epoch  # to vary the seed on every epoch
  )

  i = 0
  tb0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  loss = nil

  run = lambda do
    loader.each do |xb, yb|
      loss = train_step.call(Maurograd::Tensor.new(xb), Maurograd::Tensor.new(yb))

      if (i % 10).zero?
        tb1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        puts "Epoch #{epoch} | batch #{i} | dt=#{(tb1 - tb0).round(2)}s | loss #{loss.item}"
        tb0 = tb1
      end
      i += 1
    end
  end

  if profile && epoch == 1
    puts "Running profiler on first epoch..."
    StackProf.run(mode: :wall, out: "stackprof.dump", &run)
    puts "Profiler run complete. Output written to stackprof.dump"
  else
    run.call
  end
end

def evaluate(model, predict, x, y, batch_size:)
  model.eval
  loader = Maurograd::Datasets::Batching.batches(x, y, batch_size: batch_size, shuffle: false, seed: 0)

  correct = 0
  total = 0

  loader.each do |xb, yb|
    xb_e = Maurograd::Tensor.new(xb)
    yb_e = Maurograd::Tensor.new(yb)
    logits = predict.call(xb_e)
    pred = logits.to_host.to_a.map { |row| row.each_with_index.max[1] }
    correct += pred.zip(yb_e.to_host.to_a).count { |p, t| p == t }
    total += yb_e.shape[0]
  end

  puts "Accuracy: #{(100.0 * correct / total).round(2)}%"
end

1.upto(epochs) do |e|
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  train_epoch(model, train_step, x_train, y_train, batch_size: batch_size, seed: seed + e, epoch: e, profile: profile)
  puts "Epoch #{e} took #{(Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0).round(1)}s"
  evaluate(model, predict, x_test, y_test, batch_size: 256)
end
