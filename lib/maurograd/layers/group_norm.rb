require_relative "../tensor"
require_relative "module"

module Maurograd
  module Layers
    # Group normalization (Wu and He, 2018), for [N, C, ...] tensors: the
    # C channels are split into num_groups groups, and each sample's group
    # is normalized by its own mean and (biased) variance, over the group's
    # channels and all spatial positions:
    #
    #   x_hat = (x - mean) / sqrt(var + eps)
    #   y     = gamma * x_hat + beta              # gamma, beta per channel
    #
    # Unlike BatchNorm2D it doesn't look across the batch, so it behaves the
    # same in training and evaluation, keeps no running statistics, and
    # works with small batches. It is the usual normalization in diffusion
    # UNets. num_groups = 1 normalizes each sample over everything (like
    # LayerNorm over C, H, W); num_groups = C normalizes each channel on its
    # own (InstanceNorm).
    #
    # The math is the IR's group_norm op, one backend kernel.
    class GroupNorm < Module
      attr_reader :num_groups, :num_channels, :eps, :gamma, :beta

      # @param num_groups [Integer] a divisor of num_channels
      # @param num_channels [Integer] C
      # @param eps [Float] added to the variance
      # @param affine [Boolean] whether to learn gamma and beta
      # @raise [ArgumentError] if num_groups doesn't divide num_channels
      def initialize(num_groups, num_channels, eps: 1e-5, affine: true)
        unless num_groups.is_a?(Integer) && num_groups.positive? && (num_channels % num_groups).zero?
          raise ArgumentError, "num_channels (#{num_channels}) must be a multiple of num_groups (#{num_groups.inspect})"
        end

        @num_groups = num_groups
        @num_channels = num_channels
        @eps = eps
        return unless affine

        @gamma = Tensor.new(::Numo::SFloat.ones(num_channels), requires_grad: true)
        @beta = Tensor.new(::Numo::SFloat.zeros(num_channels), requires_grad: true)
      end

      # @param input [Tensor] [N, C, ...]
      # @return [Tensor] of the input's shape
      # @raise [ArgumentError] if the input doesn't have C channels
      def forward(input)
        unless input.ndim >= 2 && input.shape[1] == @num_channels
          raise ArgumentError, "GroupNorm expects [N, #{@num_channels}, ...], got #{input.shape.inspect}"
        end

        backend = input.backend
        gamma = @gamma || Tensor.wrap(backend.ir_kernels.cast(backend.ones([@num_channels]), input.dtype), backend)
        beta = @beta || Tensor.wrap(backend.ir_kernels.cast(backend.zeros([@num_channels]), input.dtype), backend)
        Eager.emitter(backend).group_norm(input, gamma, beta, groups: @num_groups, eps: @eps)
      end
    end
  end
end
