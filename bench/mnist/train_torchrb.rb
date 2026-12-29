# Trains a model on MNIST with torch-rb: train_maurograd.rb, line for line.
#
#   bundle exec ruby bench/mnist/train_torchrb.rb mlp|lenet cpu|mps|cuda eager [EPOCHS]
require_relative "../threads"
require "json"
begin
  require "torch"
  require "numo/narray"
rescue LoadError => e
  warn "torch-rb can't be loaded (#{e.message.lines.first.strip})"
  exit 3 # not available here: compare.rb skips it
end

name, device, _mode, epochs = ARGV
epochs = Integer(epochs || 3)
batch = 128
inputs = File.expand_path("../../tmp/mnist", __dir__)

available = {"cpu" => true, "mps" => Torch::Backends::MPS.available?, "cuda" => Torch::CUDA.available?}
unless available[device]
  warn "torch-rb has no #{device} here"
  exit 3 # not available here: compare.rb skips it
end

# A safetensors file: the header's size, the header (JSON), the values.
def load_tensors(path)
  bytes = File.binread(path)
  size = bytes.unpack1("Q<")
  JSON.parse(bytes[8, size]).to_h do |key, t|
    from, to = t["data_offsets"]
    type = {"F32" => Numo::SFloat, "I32" => Numo::Int32}.fetch(t["dtype"])
    [key, Torch.from_numo(type.from_binary(bytes[8 + size + from, to - from], t["shape"]))]
  end
end

class Flatten < Torch::NN::Module
  def forward(x) = x.reshape(x.shape[0], -1)
end

model =
  if name == "mlp"
    Torch::NN::Sequential.new(
      Torch::NN::Linear.new(784, 256), Torch::NN::ReLU.new,
      Torch::NN::Linear.new(256, 256), Torch::NN::ReLU.new,
      Torch::NN::Linear.new(256, 10)
    )
  else
    Torch::NN::Sequential.new(
      Torch::NN::Conv2d.new(1, 6, 5, padding: 2), Torch::NN::ReLU.new,
      Torch::NN::MaxPool2d.new(2, stride: 2),
      Torch::NN::Conv2d.new(6, 16, 5), Torch::NN::ReLU.new,
      Torch::NN::MaxPool2d.new(2, stride: 2),
      Flatten.new,
      Torch::NN::Linear.new(16 * 5 * 5, 120), Torch::NN::ReLU.new,
      Torch::NN::Linear.new(120, 84), Torch::NN::ReLU.new,
      Torch::NN::Linear.new(84, 10)
    )
  end
model.load_state_dict(load_tensors(File.join(inputs, "#{name}.safetensors")))
model.to(device)
optimizer = (name == "mlp") ? Torch::Optim::Adam.new(model.parameters, lr: 1e-3) : Torch::Optim::SGD.new(model.parameters, lr: 0.1)

# The batches, on the device before the clock starts.
data = load_tensors(File.join(inputs, "data.safetensors"))
shape = (name == "mlp") ? [784] : [1, 28, 28]
batches = lambda do |x, y, size|
  (x.shape[0] / size).times.map do |i|
    rows = (i * size)...((i + 1) * size)
    [x[rows].reshape(size, *shape).to(device), y[rows].to(:int64).to(device)]
  end
end
train = batches.call(data["x_train"], data["y_train"], batch)
test = batches.call(data["x_test"], data["y_test"], 500)

step = lambda do |x, y|
  optimizer.zero_grad
  loss = Torch::NN::Functional.cross_entropy(model.call(x), y)
  loss.backward
  optimizer.step
  loss
end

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
  correct = Torch.no_grad do
    test.sum { |x, y| model.call(x).argmax(1).eq(y).sum.item }
  end
  accuracies << (100.0 * correct / 10_000)
end

puts JSON.generate(framework: "torch-rb #{Torch::VERSION}", model: name, device: device, mode: "eager",
  threads: BENCH_THREADS, steps: train.size, seconds: seconds, accuracies: accuracies, losses: losses)
