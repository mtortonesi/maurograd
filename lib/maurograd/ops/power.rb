module Maurograd
  module Ops
    # Elementwise power with a constant exponent: x ** n.
    #
    # Forward: out = x ** n
    # Backward: dL/dx = grad_output * n * x ** (n - 1)
    class Power
      # x ** exponent (Tensor#**, and Tensor#/ by a Tensor).
      #
      # @param tensor [Tensor]
      # @param exponent [Numeric]
      # @return [Tensor] of the tensor's shape
      # @raise [ArgumentError] if the exponent isn't a number
      def self.apply(tensor, exponent)
        new(tensor, exponent).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(tensor, exponent)
        # Check that the exponent is a number (Integer, Float, etc.)
        unless exponent.is_a?(Numeric)
          raise ArgumentError, "The exponent must be a scalar numeric value, not a #{exponent.class}"
        end
        # Store the tensor in inputs for backtracking.
        @inputs = [tensor]
        # Store the exponent as a static parameter.
        @exponent = exponent
      end

      # (see Maurograd::Ops::Add#forward)
      def forward
        tensor = @inputs.first
        result_data = tensor.data**@exponent

        requires_grad = Ops.requires_grad?(tensor)
        result = Tensor.new(result_data, requires_grad: requires_grad, backend: @inputs.first.backend)

        result.creator = self if requires_grad
        result
      end

      # (see Maurograd::Ops::Add#backward)
      def backward(grad_output)
        tensor = @inputs.first
        return unless tensor.requires_grad

        # Local derivative: n * x^(n-1)
        local_derivative = @exponent * (tensor.data**(@exponent - 1))

        # Accumulate the gradient (chain rule)
        grad_input = grad_output * local_derivative

        tensor.accumulate_grad(grad_input)
      end
    end
  end
end
