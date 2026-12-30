# Writes what the three CIFAR-10 programs start from, so that they can't
# differ in it: the initial weights and the images, standardized and already
# shuffled. Into tmp/cifar10, as safetensors files (about 740 MB). Downloads
# CIFAR-10 (170 MB) into data/ if it isn't there.
#
#   bundle exec ruby bench/cifar10/prepare.rb [IMAGES]
#
# IMAGES keeps only that many of the 50,000 training images, for shorter
# epochs: with 12800, an epoch has 100 steps.
$LOAD_PATH.unshift(File.expand_path("../../lib", __dir__))
require "maurograd"
require "fileutils"
require_relative "model"

images = Integer(ARGV[0] || 50_000)
abort "IMAGES must be from 128, one batch, to 50000" unless (128..50_000).cover?(images)
Maurograd.backend = :cpu
root = File.expand_path("../..", __dir__)
out = File.join(root, "tmp", "cifar10")
FileUtils.mkdir_p(out)

cifar = Maurograd::Datasets::CIFAR10
cifar.download(root: File.join(root, "data"))
x_train, y_train = cifar.load(root: File.join(root, "data"), split: :train)
x_test, y_test = cifar.load(root: File.join(root, "data"), split: :test)

# One batch of this size is that many images, shuffled.
x_train, y_train = Maurograd::Datasets::Batching.batches(x_train, y_train, batch_size: images, shuffle: true, seed: 1).first
mean, std = [cifar::MEAN, cifar::STD].map { |v| Maurograd::Tensor.new(v).reshape(1, 3, 1, 1) }
x_train, x_test = [x_train, x_test].map { |x| (Maurograd::Tensor.new(x) - mean) / std }
Maurograd::SafeTensors.save({x_train: x_train, y_train: y_train, x_test: x_test, y_test: y_test}, File.join(out, "data.safetensors"))

[20, 56].each do |depth|
  Maurograd.seed!(1)
  weights = ResNet.new(depth).state_dict.transform_keys { |k| pytorch_name(k) }
  Maurograd::SafeTensors.save(weights, File.join(out, "resnet#{depth}.safetensors"))
end
puts "wrote #{Dir[File.join(out, "*.safetensors")].map { |f| File.basename(f) }.sort.join(", ")} in #{out}"
