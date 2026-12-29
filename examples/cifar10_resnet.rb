#!/usr/bin/env ruby
# A residual network (ResNet) on CIFAR-10: color photographs of 32 x 32
# pixels, in ten classes. The network for CIFAR-10 of "Deep Residual
# Learning for Image Recognition" (He et al., 2015), section 4.2.
#
#   MAUROGRAD_BACKEND=mlx bundle exec ruby examples/cifar10_resnet.rb --compile
#
# Use a GPU backend (mlx or cuda) if there is one: on an Apple M5 an epoch
# takes about 25 seconds on the GPU, and 1.5 minutes on the CPU. The first
# run downloads CIFAR-10 (170 MB) into data/.
#
# What to look at:
#
# - how a model is written as a Module of Modules (ResidualBlock, ResNet);
# - the shortcuts, y = f(x) + x. A block only has to learn how its output
#   differs from its input, and the gradient reaches the first layers
#   through the sums, whatever f does to it. --no-shortcuts leaves them out;
# - batch normalization, which keeps the activations of a network this deep
#   at a sensible scale. --no-batchnorm leaves it out.
#
# What to expect: about 86-87% of the test images right after 10 epochs (the
# paper reaches 91% with many more). With --epochs 3, one run of each gave
# 76% for the whole network, 70% without shortcuts and 47% without batch
# normalization. Accuracy jumps up and down between the first epochs, while
# the learning rate is high, and settles as it falls.
#
# --depth N gives a deeper network: 20 layers with weights (the default),
# 32, 44, 56... The paper's point was that without shortcuts a deeper
# network trains worse, not better; compare --depth 20 and --depth 56, with
# and without --no-shortcuts.
$LOAD_PATH.unshift File.expand_path("../lib", __dir__)
require "maurograd"
require "optparse"

options = {depth: 20, epochs: 10, compile: false, shortcuts: true, batchnorm: true}
OptionParser.new do |o|
  o.on("--depth N", Integer, "layers with weights: 6n + 2 (default 20)") { |v| options[:depth] = v }
  o.on("--epochs N", Integer, "default 10") { |v| options[:epochs] = v }
  o.on("--compile", "compile the training step and the evaluation") { options[:compile] = true }
  o.on("--no-shortcuts", "leave out the sums that make it residual") { options[:shortcuts] = false }
  o.on("--no-batchnorm", "leave out batch normalization") { options[:batchnorm] = false }
end.parse!
abort "--depth must be 6n + 2: 8, 14, 20, 32..." unless options[:depth] >= 8 && options[:depth] % 6 == 2

Layers = Maurograd::Layers
CIFAR10 = Maurograd::Datasets::CIFAR10

# Two 3x3 convolutions, f, and the shortcut around them: relu(f(x) + x).
class ResidualBlock < Layers::Module
  # With stride 2, the block halves the images' height and width.
  def initialize(channels_in, channels_out, stride:, shortcuts:, batchnorm:)
    norm = -> { batchnorm ? [Layers::BatchNorm2D.new(channels_out)] : [] }
    @f = Layers::Sequential.new(
      Layers::Conv2D.new(channels_in, channels_out, 3, stride: stride, padding: 1), *norm.call,
      Layers::ReLU.new,
      Layers::Conv2D.new(channels_out, channels_out, 3, padding: 1), *norm.call
    )
    return unless shortcuts

    # f(x) + x needs x in f(x)'s shape. Where the block changes it, a 1x1
    # convolution does the same to x.
    same_shape = stride == 1 && channels_in == channels_out
    @shortcut =
      if same_shape
        Layers::Sequential.new
      else
        Layers::Sequential.new(Layers::Conv2D.new(channels_in, channels_out, 1, stride: stride), *norm.call)
      end
  end

  def forward(x)
    y = @f.call(x)
    y += @shortcut.call(x) if @shortcut
    y.relu
  end
end

# One convolution, three stages of blocks with 16, 32 and 64 channels on
# images of 32, 16 and 8 pixels, the mean over each channel's image, and a
# linear classifier.
class ResNet < Layers::Module
  def initialize(depth:, shortcuts: true, batchnorm: true)
    @stem = Layers::Sequential.new(
      Layers::Conv2D.new(3, 16, 3, padding: 1), *(batchnorm ? [Layers::BatchNorm2D.new(16)] : []),
      Layers::ReLU.new
    )
    # Two convolutions a block, three stages; plus the first and the last layer.
    per_stage = (depth - 2) / 6
    channels = 16
    blocks = [16, 32, 64].flat_map do |channels_out|
      Array.new(per_stage) do |i|
        stride = (i == 0 && channels_out > 16) ? 2 : 1
        block = ResidualBlock.new(channels, channels_out, stride: stride, shortcuts: shortcuts, batchnorm: batchnorm)
        channels = channels_out
        block
      end
    end
    @blocks = Layers::Sequential.new(*blocks)
    @classifier = Layers::Linear.new(64, 10)
  end

  # x [N, 3, 32, 32] to scores [N, 10].
  def forward(x)
    features = @blocks.call(@stem.call(x)) # [N, 64, 8, 8]
    @classifier.call(features.mean(axis: [2, 3]))
  end
end

# Every channel with mean 0 and standard deviation 1 over the training set.
def standardize(images)
  mean, std = [CIFAR10::MEAN, CIFAR10::STD].map { |v| Maurograd::Tensor.new(v, backend: :cpu).reshape(1, 3, 1, 1) }
  ((Maurograd::Tensor.new(images, backend: :cpu) - mean) / std).data
end

# Each image moved by up to 4 pixels in both directions, and half of them
# mirrored: still the same objects, but never the same pixels twice, so the
# network can't learn the 50,000 images by heart. On the CPU, before the
# batch goes to the GPU.
def augment(images, rng)
  x = Maurograd::Tensor.new(images, backend: :cpu)
  n, channels, height, width = x.shape
  rows = Maurograd::Tensor.new(Maurograd::CPU.zeros([n, channels, 4, width], :f32), backend: :cpu)
  x = Maurograd.concat([rows, x, rows], axis: 2)
  columns = Maurograd::Tensor.new(Maurograd::CPU.zeros([n, channels, height + 8, 4], :f32), backend: :cpu)
  x = Maurograd.concat([columns, x, columns], axis: 3)

  # Mirrored copies: the columns, first axis for a moment, in reverse order.
  mirrored = Maurograd::CPU.take(x.permute(3, 0, 1, 2).data, (0...width + 8).to_a.reverse)
  mirrored = Maurograd::Tensor.new(mirrored, backend: :cpu).permute(1, 2, 3, 0)

  crops = Array.new(n) do |i|
    top, left = rng.rand(9), rng.rand(9)
    image = (rng.rand(2) == 0) ? x : mirrored
    image.slice(0, i..i).slice(2, top...(top + height)).slice(3, left...(left + width))
  end
  Maurograd.concat(crops, axis: 0).data
end

Maurograd.seed!(1)
CIFAR10.download
x_train, y_train = CIFAR10.load(split: :train)
x_test, y_test = CIFAR10.load(split: :test)
x_train, x_test = standardize(x_train), standardize(x_test)

model = ResNet.new(**options.slice(:depth, :shortcuts, :batchnorm))
puts "ResNet-#{options[:depth]}#{" without shortcuts" unless options[:shortcuts]}#{" without batch normalization" unless options[:batchnorm]}, " \
  "#{model.parameters.sum(&:size)} parameters, on #{Maurograd.backend.name.split("::").last}"

batch_size = 128
steps = x_train.shape[0] / batch_size
optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1, momentum: 0.9, weight_decay: 5e-4)
# The learning rate rises to 0.1 in the first epoch, then falls to 0 along
# a cosine.
schedule = Maurograd::Optim::CosineAnnealingLR.new(optimizer, t_max: options[:epochs] * steps, warmup: steps)

train_step = lambda do |x, y|
  optimizer.zero_grad
  loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(x), y)
  loss.backward
  optimizer.step
  loss
end
predict = ->(x) { model.call(x) }
if options[:compile]
  train_step = Maurograd.compile(model, optimizer, &train_step)
  predict = Maurograd.compile(model, &predict)
end

batching = Maurograd::Datasets::Batching
rng = Random.new(1)
1.upto(options[:epochs]) do |epoch|
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  model.train
  losses = batching.batches(x_train, y_train, batch_size: batch_size, seed: epoch, drop_last: true).map do |x, y|
    x = Maurograd.no_grad { augment(x, rng) }
    loss = train_step.call(Maurograd::Tensor.new(x), Maurograd::Tensor.new(y))
    schedule.step
    loss.detach
  end
  loss = losses.sum(&:item) / losses.size # reading a loss waits for the GPU: once, at the end
  seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start

  model.eval
  correct = Maurograd.no_grad do
    batching.batches(x_test, y_test, batch_size: 500, shuffle: false).sum do |x, y|
      predicted = predict.call(Maurograd::Tensor.new(x)).to_host.to_a.map { |scores| scores.index(scores.max) }
      predicted.zip(y.to_a).count { |p, t| p == t }
    end
  end
  puts format("epoch %d | training loss %.4f | test accuracy %.2f%% | %.1f s", epoch, loss, 100.0 * correct / x_test.shape[0], seconds)
end
