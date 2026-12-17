require_relative "../tensor"
require_relative "module"

module Maurograd
  module Layers
    # Flattens each sample, keeping the batch axis: [N, d1, ..., dk] ->
    # [N, d1 * ... * dk], between convolutional and dense layers.
    class Flatten < Module
      # @param input [Tensor] [N, d1, ..., dk]
      # @return [Tensor] [N, d1 * ... * dk]
      def forward(input)
        input.flatten
      end
    end
  end
end
