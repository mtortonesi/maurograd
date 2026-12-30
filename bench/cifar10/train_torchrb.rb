# Trains a residual network on CIFAR-10 with torch-rb: train_maurograd.rb, line for line.
#
#   bundle exec ruby bench/cifar10/train_torchrb.rb resnet20|resnet56 cpu|mps|cuda eager [EPOCHS]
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
inputs = File.expand_path("../../tmp/cifar10", __dir__)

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

class ResidualBlock < Torch::NN::Module
  def initialize(channels_in, channels_out, stride)
    super()
    @f = Torch::NN::Sequential.new(
      Torch::NN::Conv2d.new(channels_in, channels_out, 3, stride: stride, padding: 1),
      Torch::NN::BatchNorm2d.new(channels_out), Torch::NN::ReLU.new,
      Torch::NN::Conv2d.new(channels_out, channels_out, 3, padding: 1),
      Torch::NN::BatchNorm2d.new(channels_out)
    )
    return if stride == 1 && channels_in == channels_out

    @shortcut = Torch::NN::Sequential.new(
      Torch::NN::Conv2d.new(channels_in, channels_out, 1, stride: stride),
      Torch::NN::BatchNorm2d.new(channels_out)
    )
  end

  def forward(x) = Torch::NN::Functional.relu(@f.call(x) + (@shortcut ? @shortcut.call(x) : x))
end

class ResNet < Torch::NN::Module
  def initialize(depth)
    super()
    per_stage = (depth - 2) / 6
    @stem = Torch::NN::Sequential.new(Torch::NN::Conv2d.new(3, 16, 3, padding: 1), Torch::NN::BatchNorm2d.new(16), Torch::NN::ReLU.new)
    blocks = [[16, 16, 1], [16, 32, 2], [32, 64, 2]].flat_map do |channels_in, channels_out, stride|
      [ResidualBlock.new(channels_in, channels_out, stride)] +
        Array.new(per_stage - 1) { ResidualBlock.new(channels_out, channels_out, 1) }
    end
    @blocks = Torch::NN::Sequential.new(*blocks)
    @classifier = Torch::NN::Linear.new(64, 10)
  end

  def forward(x) = @classifier.call(@blocks.call(@stem.call(x)).mean([2, 3]))
end

model = ResNet.new(Integer(name.delete_prefix("resnet")))
# LibTorch's batch normalization also counts the batches; it doesn't use the count here.
counts = model.state_dict.select { |k, _| k.end_with?("num_batches_tracked") }
model.load_state_dict(counts.merge(load_tensors(File.join(inputs, "#{name}.safetensors"))))
model.to(device)
optimizer = Torch::Optim::SGD.new(model.parameters, lr: 0.1, momentum: 0.9, weight_decay: 5e-4)

# The batches, on the device before the clock starts.
data = load_tensors(File.join(inputs, "data.safetensors"))
batches = lambda do |x, y, size|
  (x.shape[0] / size).times.map do |i|
    rows = (i * size)...((i + 1) * size)
    [x[rows].to(device), y[rows].to(:int64).to(device)]
  end
end
train = batches.call(data["x_train"], data["y_train"], batch)
test = batches.call(data["x_test"], data["y_test"], 500)

# The learning rate rises to 0.1 in the first epoch, then falls to 0 along
# a cosine.
learning_rate = lambda do |t|
  warmup = train.size
  next 0.1 * (t + 1) / warmup if t < warmup

  0.1 * (1 + Math.cos(Math::PI * (t - warmup) / ((epochs - 1) * warmup))) / 2
end

# torch-rb doesn't tell Ruby how much memory its tensors hold, so Ruby's
# garbage collector runs too rarely for this network: without help, the
# process grows to tens of gigabytes. A collection of the young objects
# before every batch, part of what a step costs here, keeps it small.
collect = -> { GC.start(full_mark: false) }

steps_done = 0
step = lambda do |x, y|
  collect.call
  optimizer.param_groups.each { |group| group[:lr] = learning_rate.call(steps_done) }
  steps_done += 1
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
    test.sum do |x, y|
      collect.call
      model.call(x).argmax(1).eq(y).sum.item
    end
  end
  accuracies << (100.0 * correct / 10_000)
end

# The size of all the weights: weight decay, momentum and learning rate
# show in it, while the losses hardly tell.
weight_norm = Math.sqrt(model.parameters.sum { |p| (p.detach * p.detach).sum.item })

puts JSON.generate(framework: "torch-rb #{Torch::VERSION}", model: name, device: device, mode: "eager",
  threads: BENCH_THREADS, steps: train.size, seconds: seconds, accuracies: accuracies, losses: losses,
  weight_norm: weight_norm)
