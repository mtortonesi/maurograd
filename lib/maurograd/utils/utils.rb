require_relative "../cpu_array"
require_relative "../debug"
require_relative "../seed"

module Maurograd
  # Helpers shared by layers and training loops.
  module Utils
    # Each receptive field of an NCHW array as a row of a matrix,
    # [N * OH * OW, C * KH * KW] (zeros for padding cells), as the CPU
    # convolution computes it.
    #
    # @param x [Maurograd::CPU::Array, host data] [N, C, H, W], f32 or f64
    # @param kh [Integer] the window's height
    # @param kw [Integer] the window's width
    # @param stride [Integer]
    # @param padding [Integer]
    # @return [Maurograd::CPU::Array]
    def self.im2col(x, kh, kw, stride, padding)
      CPU.im2col(CPU.host(x), [kh, kw], stride, padding)
    end

    # The adjoint of im2col: sums each row back into the receptive field
    # it came from.
    #
    # @param col [Maurograd::CPU::Array, host data] [N * OH * OW, C * KH * KW]
    # @param x_shape [Array<Integer>] [N, C, H, W]
    # @param kh [Integer]
    # @param kw [Integer]
    # @param stride [Integer]
    # @param padding [Integer]
    # @return [Maurograd::CPU::Array] [N, C, H, W]
    def self.col2im(col, x_shape, kh, kw, stride, padding)
      CPU.col2im(CPU.host(col), x_shape, [kh, kw], stride, padding)
    end

    # Raises if an array holds NaNs or infinities; a no-op unless
    # Maurograd.debug is on.
    #
    # @param na [native array, host data, Tensor]
    # @param where [String] named in the error message
    # @return [void]
    # @raise [RuntimeError] for a non-finite value
    def self.assert_finite!(na, where:)
      # Off by default (see Maurograd.debug): this walks the entire array,
      # which is pure overhead on every forward/backward call once a model
      # is known to be numerically stable.
      return unless Maurograd.debug

      # Debug-only, so a host copy for non-CPU backends is acceptable.
      na = na.data if na.is_a?(Maurograd::Tensor)
      raise "Non-finite detected (NaN or Inf) at #{where}" unless CPU.all_finite?(CPU.host(na))
    end

    # Draws a float32 array of `shape` from a Gaussian(mean, std): from the
    # CPU backend's generator (which Maurograd.seed! seeds), or, given a
    # seed, from a generator of its own, so that a seed here affects only
    # this call.
    #
    # @param shape [Array<Integer>] the dimensions
    # @param mean [Float]
    # @param std [Float]
    # @param seed [Integer, nil]
    # @return [Maurograd::CPU::Array]
    def self.rand_norm(*shape, mean: 0.0, std: 1.0, seed: nil)
      generator = seed.nil? ? CPU.generator : CPU::Generator.new(seed)
      (generator.normal(shape, :f32) * std) + mean
    end

    # Scales the gradients of params down, in place, so that their global
    # L2 norm (of all of them together) is at most max_norm, as PyTorch's
    # clip_grad_norm_. Call it between backward and the optimizer's step.
    #
    # @param params [Array<Tensor>] e.g. model.parameters; those without a gradient are skipped
    # @param max_norm [Float]
    # @param eps [Float] keeps the scale finite
    # @return [Float] the norm before clipping
    def self.clip_grad_norm_(params, max_norm, eps: 1e-6)
      total_sq = 0.0

      params.each do |p|
        next unless p.grad
        g = p.grad
        # Sum of squared gradient elements.
        total_sq += p.backend.item(p.backend.sum(g * g))
      end

      total_norm = Math.sqrt(total_sq)
      if total_norm > max_norm
        scale = max_norm / (total_norm + eps)
        params.each do |p|
          next unless p.grad
          p.grad *= scale
        end
      end

      total_norm
    end
  end
end
