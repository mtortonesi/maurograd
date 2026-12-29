# The two models, in Maurograd. train_torchrb.rb and train_pytorch.py write
# the same ones out in their own framework.
MODELS = {
  "mlp" => lambda do
    Maurograd::Layers::Sequential.new(
      Maurograd::Layers::Linear.new(784, 256), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(256, 256), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(256, 10)
    )
  end,
  "lenet" => lambda do
    Maurograd::Layers::Sequential.new(
      Maurograd::Layers::Conv2D.new(1, 6, 5, padding: 2), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::MaxPool2D.new(2, stride: 2),
      Maurograd::Layers::Conv2D.new(6, 16, 5), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::MaxPool2D.new(2, stride: 2),
      Maurograd::Layers::Flatten.new,
      Maurograd::Layers::Linear.new(16 * 5 * 5, 120), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(120, 84), Maurograd::Layers::ReLU.new,
      Maurograd::Layers::Linear.new(84, 10)
    )
  end
}.freeze
