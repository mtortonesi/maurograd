require_relative "../tensor"

module Maurograd
  module Losses
    # Multi-class cross-entropy on logits, through a numerically stable
    # log-softmax (IR::Compositions.cross_entropy_with_logits):
    #
    #   L = -mean_n( sum_c target[n, c] * log_softmax(logits)[n, c] )
    #
    # The target is either class indices [N] (one-hot encoded first) or
    # vectors [N, C]: one-hot, or class distributions. The gradient with
    # respect to the logits is (softmax(logits) - target) / N.
    class CrossEntropyWithLogits
      # @param logits [Tensor] [N, C]
      # @param target [Tensor] [N] class indices (of any integer type), or
      #   [N, C] one-hot vectors or class distributions of the logits' dtype
      # @return [Tensor] the mean loss, a scalar
      # @raise [ArgumentError] for logits that aren't [N, C], a target that
      #   doesn't match them, or a class index out of range
      def self.apply(logits, target)
        backend = logits.backend
        if target.ndim == 1 && target.dtype != :i32
          target = Tensor.wrap(backend.ir_kernels.cast(target.data, :i32), backend)
        end
        IR::Compositions.cross_entropy_with_logits(Eager.emitter(backend), logits, target)
      end
    end
  end
end
