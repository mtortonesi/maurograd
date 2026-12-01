require_relative "../utils/utils"

module Maurograd
  module Ops
    # Elementwise addition: a + b, with broadcasting.
    #
    # Forward: out = a + b
    # Backward:
    #   dL/da = grad_output, dL/db = grad_output, each summed over the axes
    #   its input was broadcast along (Utils.unbroadcast)
    #
    # The simplest op, and the one whose #forward and #backward document
    # the protocol every op follows (see Maurograd::Ops).
    class Add
      # a + b (Tensor#+).
      #
      # @param a [Tensor]
      # @param b [Tensor] broadcastable against a
      # @return [Tensor] of the broadcast shape
      def self.apply(a, b)
        new(a, b).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(a, b)
        @inputs = [a, b]
      end

      # Computes the output from the inputs' data, on their backend. When
      # some input requires grad (outside Maurograd.no_grad), the output
      # requires grad too, and records this op as its creator, so that
      # Tensor#backward can reach #backward.
      #
      # @return [Tensor] the output
      # @raise [ArgumentError] if the inputs are on different backends
      def forward
        a, b = @inputs
        @backend = Ops.backend_of(a, b)
        result_data = a.data + b.data

        requires_grad = Ops.requires_grad?(a, b)

        result = Tensor.new(result_data, requires_grad: requires_grad, backend: @inputs.first.backend)
        result.creator = self if requires_grad
        result
      end

      # Adds dL/d(input) to the gradient of every input that requires grad
      # (Tensor#accumulate_grad), given dL/d(output). Tensor#backward calls
      # it once, after every use of the output has contributed to
      # grad_output.
      #
      # @param grad_output [native array] dL/d(output), of the output's shape
      # @return [void]
      def backward(grad_output)
        a, b = @inputs

        # Note: We explicitly address the broadcasting issue because in the Add
        # operation case broadcasting is "wild" and very common. You can add a
        # scalar to a matrix, or a row vector to a matrix. This is the typical
        # case of bias in CNNs: you have an image [64,32,32] (64 channels) and
        # you add a bias of [64,1,1]. Numo expands the bias across all pixels.
        # Backward has to add the gradients of all those pixels to get back to
        # the single bias value. Without unbroadcast, the bias would learn
        # nothing.

        if a.requires_grad
          # The derivative of a + b w.r.t. a is 1.
          # The gradient is simply grad_output, but we must handle broadcasting.
          grad_a = Utils.unbroadcast(grad_output, a.shape, @backend)
          a.accumulate_grad(grad_a)
        end

        if b.requires_grad
          # The derivative of a + b w.r.t. b is 1.
          grad_b = Utils.unbroadcast(grad_output, b.shape, @backend)
          b.accumulate_grad(grad_b)
        end
      end
    end
  end
end
