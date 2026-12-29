# Trains a model on MNIST with Maurograd, and prints its times, losses and
# accuracies as a line of JSON. Run prepare.rb first; see compare.rb.
#
#   bundle exec ruby bench/mnist/train_maurograd.rb mlp|lenet cpu|mlx|cuda [eager|compiled] [EPOCHS]
require_relative "../threads"
$LOAD_PATH.unshift(File.expand_path("../../lib", __dir__))
require "maurograd"
require "json"
require_relative "models"

name, device, mode, epochs = ARGV
epochs = Integer(epochs || 3)
batch = 128
inputs = File.expand_path("../../tmp/mnist", __dir__)

begin
  Maurograd.backend = device.to_sym
rescue LoadError, ArgumentError => e
  warn e.message
  exit 3 # not available here: compare.rb skips it
end

model = MODELS.fetch(name).call
weights = Maurograd::SafeTensors.load(File.join(inputs, "#{name}.safetensors"))
model.load_state_dict(weights.transform_keys { |k| "layers.#{k.sub("weight", "weights")}" })
model.to(device.to_sym)
optimizer = (name == "mlp") ? Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3) : Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)

# The batches, on the device before the clock starts.
data = Maurograd::SafeTensors.load(File.join(inputs, "data.safetensors"))
shape = (name == "mlp") ? [784] : [1, 28, 28]
batches = lambda do |x, y, size|
  Maurograd::Datasets::Batching.batches(x, y, batch_size: size, shuffle: false, drop_last: true).map do |xb, yb|
    [Maurograd::Tensor.new(xb).reshape(size, *shape), Maurograd::Tensor.new(yb)]
  end
end
train = batches.call(data["x_train"], data["y_train"], batch)
test = batches.call(data["x_test"], data["y_test"], 500)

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
  losses.concat(train.map { |x, y| step.call(x, y).detach }.map(&:item))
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

puts JSON.generate(framework: "maurograd #{Maurograd::VERSION}", model: name, device: device, mode: mode || "eager",
  threads: BENCH_THREADS, steps: train.size, seconds: seconds, accuracies: accuracies, losses: losses)
