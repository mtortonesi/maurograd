require_relative "../tensor"

module Maurograd
  # Loss functions: each class's .apply takes Tensors and returns a scalar
  # Tensor, recorded for autograd like any other operation (each is an
  # IR::Compositions function, run on the eager emitter).
  module Losses
    # Binary Cross-Entropy (BCE) loss for probabilities, averaged over every
    # element (IR::Compositions.bce):
    #
    #   L = - mean( y * log(p + eps) + (1 - y) * log(1 - p + eps) )
    #
    # For logits, prefer Losses::BCEWithLogits, which is stable without an
    # epsilon.
    class BCE
      # @param pred [Tensor] probabilities, in [0, 1], any shape
      # @param target [Tensor] of pred's shape and dtype, in [0, 1]
      # @param eps [Float] a small constant for numerical stability
      # @return [Tensor] the mean loss, a scalar
      # @raise [ArgumentError] if the shapes differ
      def self.apply(pred, target, eps: 1e-8)
        IR::Compositions.bce(Eager.emitter(pred.backend), pred, target, eps: eps)
      end
    end
  end
end
