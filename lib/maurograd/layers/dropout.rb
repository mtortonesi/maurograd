require_relative "../tensor"
require_relative "module"

module Maurograd
  module Layers
    # Dropout Layer (high-level API).
    #
    # Has no parameters; it only remembers the drop probability and whether
    # it is in training mode (dropout active) or eval mode (identity).
    # In training mode each element is zeroed with probability p and the
    # others are scaled by 1 / (1 - p), so the expected value is unchanged
    # (IR::Compositions.dropout); the masks come from the backend's random
    # generator (see Maurograd.seed).
    #
    # Like PyTorch, a freshly constructed layer is in training mode: call
    # #eval (usually on the whole model) before evaluating it.
    class Dropout < Module
      attr_reader :p

      # @param p [Float] the probability of dropping each element, in [0, 1]
      # @raise [ArgumentError] for p outside [0, 1]
      def initialize(p = 0.5)
        unless p.is_a?(Numeric) && p >= 0.0 && p <= 1.0
          raise ArgumentError, "dropout probability must be in [0, 1], got #{p.inspect}"
        end

        @p = p
      end

      # Drops elements in training mode; the identity in evaluation mode.
      #
      # @param input [Tensor]
      # @return [Tensor] of the input's shape
      def forward(input)
        IR::Compositions.dropout(Eager.emitter(input.backend), input, p: @p, training: training?)
      end
    end
  end
end
