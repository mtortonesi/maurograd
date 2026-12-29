# Writes what the three MNIST programs start from, so that they can't
# differ in it: the initial weights of both models and the images, already
# shuffled. Into tmp/mnist, as safetensors files (about 220 MB). Downloads
# MNIST into data/ if it isn't there.
#
#   bundle exec ruby bench/mnist/prepare.rb
$LOAD_PATH.unshift(File.expand_path("../../lib", __dir__))
require "maurograd"
require "fileutils"
require_relative "models"

root = File.expand_path("../..", __dir__)
out = File.join(root, "tmp", "mnist")
FileUtils.mkdir_p(out)

mnist = Maurograd::Datasets::MNIST
mnist.download(root: File.join(root, "data"))
x_train, y_train = mnist.load(root: File.join(root, "data"), split: :train)
x_test, y_test = mnist.load(root: File.join(root, "data"), split: :test)

# One batch of the whole training set is the set, shuffled.
x_train, y_train = Maurograd::Datasets::Batching.batches(x_train, y_train, batch_size: 60_000, shuffle: true, seed: 1).first
x_train, x_test = [x_train, x_test].map { |x| Maurograd::Tensor.new(x).reshape(-1, 784) }
Maurograd::SafeTensors.save({x_train: x_train, y_train: y_train, x_test: x_test, y_test: y_test}, File.join(out, "data.safetensors"))

# Maurograd's layers keep their weights as PyTorch's do; only the names
# differ: "layers.0.weights" there is "0.weight" here.
#
# Biases start random and small, as PyTorch's do, not at Maurograd's zeros.
# With zeros, the convolution of MNIST's black background is exactly 0,
# where ReLU's gradient jumps from 0 to 1, and LibTorch 2.15 returns
# rounding noise there on an M5: its bias gradients then differ from
# everyone else's (Maurograd's, PyTorch 2.16's, and both in float64).
MODELS.each do |name, build|
  Maurograd.seed!(1)
  weights = build.call.state_dict.transform_keys { |k| k.delete_prefix("layers.").sub("weights", "weight") }
  weights.each_key.grep(/bias/) do |k|
    fan_in = weights[k.sub("bias", "weight")].shape.drop(1).reduce(:*)
    weights[k] = ((Maurograd.rand(*weights[k].shape) * 2.0 - 1.0) / Math.sqrt(fan_in)).to_host
  end
  Maurograd::SafeTensors.save(weights, File.join(out, "#{name}.safetensors"))
end
puts "wrote #{Dir[File.join(out, "*.safetensors")].map { |f| File.basename(f) }.sort.join(", ")} in #{out}"
