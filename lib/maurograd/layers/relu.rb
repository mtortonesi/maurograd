require_relative "../tensor"
require_relative "module"

module Maurograd
  # Layers: modules that own parameters (or none) and apply ops, built on
  # Layers::Module, as PyTorch's nn.Module subclasses are.
  module Layers
    # max(0, x), elementwise, as a layer (Tensor#relu).
    class ReLU < Module
      # @param input [Tensor]
      # @return [Tensor] of the input's shape
      def forward(input)
        input.relu
      end
    end
  end
end
