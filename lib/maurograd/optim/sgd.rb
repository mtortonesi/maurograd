require_relative "optimizer"
require_relative "updates"

module Maurograd
  module Optim
    # Stochastic Gradient Descent (SGD), with optional momentum and weight decay.
    #
    # Plain SGD (the default, momentum: 0, weight_decay: 0) is the simplest
    # optimizer:
    #
    #   param = param - lr * grad
    #
    # Weight decay adds an L2 penalty (weight_decay/2 * ||param||^2) to the
    # loss. Its gradient is weight_decay * param, so we simply fold it into
    # the gradient before doing anything else:
    #
    #   g = grad + weight_decay * param
    #
    # Momentum keeps a "velocity" v per parameter: an exponentially decaying
    # sum of past gradients. Consistent gradient directions build up speed,
    # while directions that keep flipping sign (noise, or oscillation across a
    # narrow valley) largely cancel out:
    #
    #   v     = momentum * v + g
    #   param = param - lr * v
    #
    # This is the formulation PyTorch uses (velocity accumulates raw
    # gradients, lr is applied at update time), so results are directly
    # comparable. On the first step v is initialized to g itself, so the
    # first update is identical to plain SGD.
    #
    # We keep it intentionally small and readable (didactic goal).
    class SGD < Optimizer
      state_arrays :velocities

      attr_reader :lr, :momentum, :weight_decay

      # @param params [Array<Tensor>] e.g. model.parameters
      # @param lr [Float] the learning rate
      # @param momentum [Float] 0 for plain SGD
      # @param weight_decay [Float] the L2 penalty's coefficient
      # @raise [ArgumentError] for a negative momentum or weight decay
      def initialize(params, lr: 1e-2, momentum: 0.0, weight_decay: 0.0)
        super(params)
        raise ArgumentError, "momentum must be >= 0, got #{momentum}" if momentum.negative?
        raise ArgumentError, "weight_decay must be >= 0, got #{weight_decay}" if weight_decay.negative?

        @lr = lr
        @momentum = momentum
        @weight_decay = weight_decay

        # Velocity buffers (native arrays), aligned with @params (set on the
        # first step that touches each parameter). Arrays are never
        # modified in place, so the first velocity can simply be the
        # gradient array itself.
        @velocities = Array.new(params.size)
      end

      # The numbers of a step: the learning rate (which a scheduler may
      # change), momentum and weight decay.
      #
      # @return [Hash{Symbol => Numeric}]
      def step_hyperparameters = {lr: @lr, momentum: @momentum, weight_decay: @weight_decay}

      private

      # One optimization step (see Optimizer#step): parameters without a
      # gradient yet are skipped; each parameter's .data is replaced (the
      # Tensor object stays the same).
      def apply_step(hypers)
        each_update(hypers) do |p, grad, i, emitter, scalars|
          bk = p.backend
          param, velocity = Updates.sgd(
            emitter, operand(p.data, bk, p.type), operand(grad, bk), operand(@velocities[i], bk, p.type), **scalars
          )
          p.data = param.data
          @velocities[i] = velocity&.data
        end
      end
    end
  end
end
