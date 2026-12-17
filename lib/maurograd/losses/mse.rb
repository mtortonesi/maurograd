require_relative "../tensor"

module Maurograd
  module Losses
    # Mean Squared Error (MSE) loss: mean((pred - target)^2), over every
    # element (IR::Compositions.mse).
    class MSE
      # @param pred [Tensor] any shape
      # @param target [Tensor] of pred's shape and dtype
      # @return [Tensor] mean((pred - target)^2), a scalar
      # @raise [ArgumentError] if the shapes differ
      def self.apply(pred, target)
        IR::Compositions.mse(Eager.emitter(pred.backend), pred, target)
      end
    end
  end
end
