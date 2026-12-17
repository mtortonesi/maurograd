require_relative "../tensor"

module Maurograd
  module Losses
    # Binary cross-entropy on logits: BCE applied to sigmoid(logits), in one
    # numerically stable step. The usual loss for a GAN discriminator, and
    # for any model with a yes/no (or 0..1) output.
    #
    # Per element, with z the logit and y the target in [0, 1]:
    #
    #   l = -[y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z))]
    #     = softplus(z) - y * z
    #     = max(z, 0) - y * z + log(1 + e^-|z|)
    #
    # The last form never overflows, and never takes the log of 0, which
    # Losses::BCE on probabilities has to prevent with an epsilon: there a
    # confident wrong prediction (sigmoid(z) rounding to 0 or 1) gives a
    # loss capped by the epsilon and a gradient that vanishes, while here
    # the loss keeps growing linearly and the gradient stays -1 or 1.
    #
    # Its gradients: dl/dz = sigmoid(z) - y, dl/dy = -z.
    #
    # reduction: :mean (default) averages over every element; :sum adds
    # them up, e.g. for a Bernoulli log-likelihood summed over the pixels of
    # an image.
    class BCEWithLogits
      # The reductions .apply accepts.
      REDUCTIONS = %i[mean sum].freeze

      # @param logits [Tensor] any shape
      # @param target [Tensor] of the logits' shape and dtype, in [0, 1]
      # @param reduction [Symbol] :mean or :sum, over every element
      # @return [Tensor] a scalar
      # @raise [ArgumentError] for an unknown reduction, or shapes that differ
      def self.apply(logits, target, reduction: :mean)
        unless REDUCTIONS.include?(reduction)
          raise ArgumentError, "reduction must be one of #{REDUCTIONS.inspect}, got #{reduction.inspect}"
        end

        IR::Compositions.bce_with_logits(Eager.emitter(logits.backend), logits, target, reduction: reduction)
      end
    end
  end
end
