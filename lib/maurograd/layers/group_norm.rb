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
    # It is built from autograd ops (reshape, mean, arithmetic), so its
    # gradient comes for free on every backend.
    class GroupNorm < Module
      attr_reader :num_groups, :num_channels, :eps, :gamma, :beta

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

      def forward(input)
        unless input.ndim >= 2 && input.shape[1] == @num_channels
          raise ArgumentError, "GroupNorm expects [N, #{@num_channels}, ...], got #{input.shape.inspect}"
        end

        n = input.shape[0]
        x = input.reshape(n, @num_groups, -1)
        centered = x - x.mean(axis: 2, keepdims: true)
        var = (centered * centered).mean(axis: 2, keepdims: true)
        y = (centered * ((var + @eps)**-0.5)).reshape(input.shape)
        return y unless @gamma

        affine_shape = [1, @num_channels] + [1] * (input.ndim - 2)
        (y * @gamma.reshape(affine_shape)) + @beta.reshape(affine_shape)
      end
    end
  end
end
