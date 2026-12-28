require_relative "../tensor"
require_relative "module"

module Maurograd
  module Layers
    # BatchNorm2D Layer (high-level API), for NCHW tensors.
    #
    # Owns the trainable per-channel scale/shift (gamma/beta) and the
    # non-trainable running mean/variance used at eval time. In training
    # mode it normalizes with the IR's batchnorm2d op (one kernel), and
    # updates the running statistics from the batch's (the variance
    # unbiased); in evaluation mode, IR::Compositions.batchnorm2d_eval.
    #
    # running_mean/running_var are plain native arrays of the layer's
    # backend (Maurograd::CPU::Array on the CPU backend), not Tensors: they are
    # statistics, not parameters trained by gradient descent, so they must
    # NOT appear in #parameters (Optim::SGD#step would otherwise try to
    # update them with a gradient they don't have); Module only collects
    # Tensors, so they don't. They are declared as buffers instead, which
    # #to and #state_dict handle. In training mode, forward replaces them with
    # their updated values.
    #
    class BatchNorm2D < Module
      # Moved by #to and saved by #state_dict with the parameters.
      buffers :running_mean, :running_var

      attr_accessor :gamma, :beta, :running_mean, :running_var, :momentum, :eps

      # @param num_features [Integer] the channels, C
      # @param momentum [Float] the weight of each batch in the running statistics
      # @param eps [Float] added to the variance
      def initialize(num_features, momentum: 0.1, eps: 1e-5)
        @momentum = momentum
        @eps = eps

        @gamma = Maurograd::Tensor.new(CPU.full([num_features], 1.0, :f32), requires_grad: true)
        @beta = Maurograd::Tensor.new(CPU.zeros([num_features], :f32), requires_grad: true)

        @running_mean = @gamma.backend.zeros([num_features])
        @running_var = @gamma.backend.ones([num_features])
      end

      # Normalizes by the batch's statistics in training mode (updating the
      # running ones), by the running statistics in evaluation mode.
      #
      # @param input [Tensor] [N, C, H, W]
      # @return [Tensor] [N, C, H, W]
      def forward(input)
        backend = input.backend
        b = Eager.emitter(backend)
        unless training?
          running = [@running_mean, @running_var].map { |s| Tensor.wrap(s, backend) }
          return IR::Compositions.batchnorm2d_eval(b, input, @gamma, @beta, *running, eps: @eps)
        end

        y = b.batchnorm2d(input, @gamma, @beta, eps: @eps)
        # What the kernel kept for the gradient has the statistics too.
        update_running_statistics(b, input, y.creator&.saved)
        y
      end

      private

      def update_running_statistics(b, input, saved)
        mean, var = Maurograd.no_grad { b.with_saved(saved) { b.batchnorm2d_statistics(input) } }
        @running_mean = (@running_mean * (1.0 - @momentum)) + (mean.data * @momentum)
        @running_var = (@running_var * (1.0 - @momentum)) + (var.data * @momentum)
        input.backend.eval_async([@running_mean, @running_var])
      end
    end
  end
end
