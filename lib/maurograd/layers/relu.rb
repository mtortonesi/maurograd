require_relative "../ops/relu"
require_relative "module"

module Maurograd
  # Layers: modules that own parameters (or none) and apply ops, built on
  # Layers::Module, as PyTorch's nn.Module subclasses are.
  module Layers
    # max(0, x), elementwise, as a layer (see Ops::ReLU).
    class ReLU < Module
      # @param input [Tensor]
      # @return [Tensor] of the input's shape
      def forward(input)
        Maurograd::Ops::ReLU.apply(input)
      end
    end
  end
end
