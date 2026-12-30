# The model, in Maurograd: the network of examples/cifar10_resnet.rb.
# train_torchrb.rb and train_pytorch.py write the same one out in their own
# framework.
Layers = Maurograd::Layers

class ResidualBlock < Layers::Module
  def initialize(channels_in, channels_out, stride)
    @f = Layers::Sequential.new(
      Layers::Conv2D.new(channels_in, channels_out, 3, stride: stride, padding: 1),
      Layers::BatchNorm2D.new(channels_out), Layers::ReLU.new,
      Layers::Conv2D.new(channels_out, channels_out, 3, padding: 1),
      Layers::BatchNorm2D.new(channels_out)
    )
    return if stride == 1 && channels_in == channels_out

    @shortcut = Layers::Sequential.new(
      Layers::Conv2D.new(channels_in, channels_out, 1, stride: stride),
      Layers::BatchNorm2D.new(channels_out)
    )
  end

  def forward(x) = (@f.call(x) + (@shortcut ? @shortcut.call(x) : x)).relu
end

class ResNet < Layers::Module
  def initialize(depth)
    per_stage = (depth - 2) / 6
    @stem = Layers::Sequential.new(Layers::Conv2D.new(3, 16, 3, padding: 1), Layers::BatchNorm2D.new(16), Layers::ReLU.new)
    blocks = [[16, 16, 1], [16, 32, 2], [32, 64, 2]].flat_map do |channels_in, channels_out, stride|
      [ResidualBlock.new(channels_in, channels_out, stride)] +
        Array.new(per_stage - 1) { ResidualBlock.new(channels_out, channels_out, 1) }
    end
    @blocks = Layers::Sequential.new(*blocks)
    @classifier = Layers::Linear.new(64, 10)
  end

  def forward(x) = @classifier.call(@blocks.call(@stem.call(x)).mean(axis: [2, 3]))
end

# Maurograd's name of a weight, as PyTorch's: "blocks.layers.0.f.layers.1.gamma"
# there is "blocks.0.f.1.weight" here.
def pytorch_name(name)
  name.gsub("layers.", "").sub(/(weights|gamma)\z/, "weight").sub(/beta\z/, "bias")
end
