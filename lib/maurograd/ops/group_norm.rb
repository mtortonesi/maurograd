require_relative "../tensor"

module Maurograd
  module Ops
    # Group normalization (see Layers::GroupNorm) of an [N, C, ...] tensor,
    # as one op: each sample's group of C / groups channels is normalized
    # by its own mean and biased variance, then each channel is scaled by
    # gamma and shifted by beta (both [C], or nil).
    #
    # Backward, per (sample, group) of K elements, with dxhat = dout * gamma:
    #
    #   dgamma = sum(dout * x_hat),  dbeta = sum(dout)     (over N and space)
    #   dx = inv_std / K * (K * dxhat - sum(dxhat) - x_hat * sum(dxhat * x_hat))
    #
    # the same derivation as BatchNorm2D's, over a different set of
    # elements. The math is a backend kernel (in C on the CPU backend), so
    # the op costs one pass forward and two backward, instead of the dozen
    # a composition of autograd ops would take.
    class GroupNorm
      # Group normalization (Layers::GroupNorm).
      #
      # @param input [Tensor] [N, C, ...]
      # @param gamma [Tensor, nil] the scale, [C]
      # @param beta [Tensor, nil] the shift, [C]
      # @param groups [Integer] a divisor of C
      # @param eps [Float] added to the variance
      # @return [Tensor] of the input's shape
      def self.apply(input, gamma, beta, groups:, eps: 1e-5)
        new(input, gamma, beta, groups, eps).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(input, gamma, beta, groups, eps)
        @inputs = [input, gamma, beta].compact
        @input = input
        @gamma = gamma
        @beta = beta
        @groups = groups
        @eps = eps
      end

      # (see Maurograd::Ops: the old op protocol)
      def forward
        @backend = bk = Ops.backend_of(*@inputs)
        y, @ctx = bk.group_norm_forward(@input.data, @gamma&.data, @beta&.data, @groups, @eps)
        requires_grad = Ops.requires_grad?(*@inputs)
        @ctx = nil unless requires_grad

        out = Tensor.new(y, requires_grad: requires_grad, backend: bk)
        out.creator = self if requires_grad
        out
      end

      # (see Maurograd::Ops: the old op protocol)
      def backward(grad_output)
        dout = grad_output.is_a?(Tensor) ? grad_output.data : grad_output
        dx, dgamma, dbeta = @backend.group_norm_backward(@ctx, dout)

        @gamma.accumulate_grad(dgamma) if @gamma&.requires_grad
        @beta.accumulate_grad(dbeta) if @beta&.requires_grad
        @input.accumulate_grad(dx) if @input.requires_grad
      end
    end
  end
end
