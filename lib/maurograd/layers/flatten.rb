require_relative "../ops/flatten"
require_relative "module"

module Maurograd
  module Layers
    # Flattens each sample, keeping the batch axis: [N, d1, ..., dk] ->
    # [N, d1 * ... * dk], between convolutional and dense layers.
    class Flatten < Module
      # @param input [Tensor] [N, d1, ..., dk]
      # @return [Tensor] [N, d1 * ... * dk]
      def forward(input)
        Maurograd::Ops::Flatten.apply(input)
      end
    end
  end
end
