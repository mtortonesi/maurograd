# Small models covering the layers' training paths, for tests that train
# them traced or compiled against eager: each with how to build it (seeded
# by the caller), its input shape, its target (shape and kind, as
# IRKernelCheck#ir_input takes them) and its loss.
module TrainingModels
  layers = Maurograd::Layers
  losses = Maurograd::Losses

  MODELS = {
    "an MLP with cross-entropy" => {
      build: -> { layers::Sequential.new(layers::Linear.new(6, 8), layers::ReLU.new, layers::Linear.new(8, 3)) },
      input: [4, 6], target: [[4], [:indices, 3]],
      loss: ->(out, y) { losses::CrossEntropyWithLogits.apply(out, y) }
    },
    "a CNN with BatchNorm2D, max pooling and Dropout" => {
      build: lambda do
        layers::Sequential.new(
          layers::Conv2D.new(1, 3, 3, padding: 1), layers::BatchNorm2D.new(3), layers::ReLU.new, layers::MaxPool2D.new(2),
          layers::Conv2D.new(3, 4, 3, stride: 2, padding: 1), layers::Dropout.new(0.3), layers::Flatten.new, layers::Linear.new(16, 3)
        )
      end,
      input: [2, 1, 8, 8], target: [[2], [:indices, 3]],
      loss: ->(out, y) { losses::CrossEntropyWithLogits.apply(out, y) }
    },
    "a decoder with ConvTranspose2D, GroupNorm, SiLU and Upsample2D" => {
      build: lambda do
        layers::Sequential.new(
          layers::Linear.new(5, 16), layers::Reshape.new(4, 2, 2), layers::ConvTranspose2D.new(4, 4, 3, stride: 2, padding: 1, output_padding: 1),
          layers::GroupNorm.new(2, 4), layers::SiLU.new, layers::Upsample2D.new(scale: 2), layers::Conv2D.new(4, 1, 3, padding: 1)
        )
      end,
      input: [2, 5], target: [[2, 1, 8, 8], :normal],
      loss: ->(out, y) { losses::MSE.apply(out, y) }
    },
    "a sigmoid head with binary cross-entropy" => {
      build: -> { layers::Sequential.new(layers::Linear.new(6, 5), layers::Tanh.new, layers::Linear.new(5, 2), layers::Sigmoid.new) },
      input: [4, 6], target: [[4, 2], :unit],
      loss: ->(out, y) { losses::BCE.apply(out, y) }
    }
  }.freeze
end
