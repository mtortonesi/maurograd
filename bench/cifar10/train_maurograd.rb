# Trains a residual network on CIFAR-10 with Maurograd, and prints its times, losses and
# accuracies as a line of JSON. Run prepare.rb first; see compare.rb.
#
#   bundle exec ruby bench/cifar10/train_maurograd.rb resnet20|resnet56 cpu|mlx|cuda [eager|compiled] [EPOCHS]
require_relative "../threads"
$LOAD_PATH.unshift(File.expand_path("../../lib", __dir__))
require "maurograd"
require "json"
require_relative "model"

name, device, mode, epochs = ARGV
epochs = Integer(epochs || 3)
batch = 128
inputs = File.expand_path("../../tmp/cifar10", __dir__)

begin
  Maurograd.backend = device.to_sym
rescue LoadError, ArgumentError => e
  warn e.message
  exit 3 # not available here: compare.rb skips it
end

model = ResNet.new(Integer(name.delete_prefix("resnet")))
weights = Maurograd::SafeTensors.load(File.join(inputs, "#{name}.safetensors"))
model.load_state_dict(model.state_dict.to_h { |k, _| [k, weights.fetch(pytorch_name(k))] })
model.to(device.to_sym)
optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1, momentum: 0.9, weight_decay: 5e-4)

# The batches, on the device before the clock starts.
data = Maurograd::SafeTensors.load(File.join(inputs, "data.safetensors"))
batches = lambda do |x, y, size|
  Maurograd::Datasets::Batching.batches(x, y, batch_size: size, shuffle: false, drop_last: true).map do |xb, yb|
    [Maurograd::Tensor.new(xb), Maurograd::Tensor.new(yb)]
  end
end
train = batches.call(data["x_train"], data["y_train"], batch)
test = batches.call(data["x_test"], data["y_test"], 500)

# The learning rate rises to 0.1 in the first epoch, then falls to 0 along
# a cosine.
schedule = Maurograd::Optim::CosineAnnealingLR.new(optimizer, t_max: epochs * train.size, warmup: train.size)

step = lambda do |x, y|
  optimizer.zero_grad
  loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(x), y)
  loss.backward
  optimizer.step
  loss
end
step = Maurograd.compile(model, optimizer, &step) if mode == "compiled"

losses = []
seconds = []
accuracies = []
epochs.times do
  model.train
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  # Reading the losses waits for the device, so once, at the end.
  epoch_losses = train.map do |x, y|
    loss = step.call(x, y).detach
    schedule.step
    loss
  end
  losses.concat(epoch_losses.map(&:item))
  seconds << Process.clock_gettime(Process::CLOCK_MONOTONIC) - start

  model.eval
  correct = Maurograd.no_grad do
    test.sum do |x, y|
      predicted = model.call(x).to_host.to_a.map { |row| row.index(row.max) }
      predicted.zip(y.to_host.to_a).count { |p, t| p == t }
    end
  end
  accuracies << (100.0 * correct / 10_000)
end

# The size of all the weights: weight decay, momentum and learning rate
# show in it, while the losses hardly tell.
weight_norm = Math.sqrt(model.parameters.sum { |p| (p.detach * p.detach).sum.item })

puts JSON.generate(framework: "maurograd #{Maurograd::VERSION}", model: name, device: device, mode: mode || "eager",
  threads: BENCH_THREADS, steps: train.size, seconds: seconds, accuracies: accuracies, losses: losses,
  weight_norm: weight_norm)
