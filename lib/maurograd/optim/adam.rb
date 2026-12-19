require_relative "optimizer"
require_relative "updates"

module Maurograd
  module Optim
    # Adam (Kingma & Ba, 2014): "adaptive moment estimation".
    #
    # Adam keeps two running averages per parameter:
    #
    #   m = beta1 * m + (1 - beta1) * g        # 1st moment: mean of gradients
    #   v = beta2 * v + (1 - beta2) * g^2      # 2nd moment: mean of squared gradients
    #
    # m plays the role of momentum. v tracks how large the gradients of each
    # individual weight usually are, so dividing by sqrt(v) gives every
    # weight its own effective step size: weights with consistently large
    # gradients take smaller steps, weights with tiny gradients take larger
    # ones.
    #
    # Both averages start at zero, so in the first steps they are biased
    # towards zero (after one step, m is only (1 - beta1) * g, i.e. 10% of
    # g with the default beta1). Bias correction undoes that:
    #
    #   m_hat = m / (1 - beta1^t)
    #   v_hat = v / (1 - beta2^t)
    #
    # where t is the step count (starting at 1). Then:
    #
    #   param = param - lr * m_hat / (sqrt(v_hat) + eps)
    #
    # (computed as PyTorch does, with the bias corrections folded into the
    # step size and eps: see Updates.adam)
    #
    # A useful consequence: on the very first step m_hat = g and
    # v_hat = g^2, so every weight moves by almost exactly lr (in the
    # direction opposite to its gradient), regardless of the gradient's
    # magnitude. lr in Adam is therefore roughly "how far each weight moves
    # per step", which is why its default (1e-3) is much smaller than
    # typical SGD learning rates.
    #
    # weight_decay here is the classic L2 penalty folded into the gradient
    # (g = grad + weight_decay * param), exactly as PyTorch's Adam does. Note
    # that this interacts with the adaptive scaling (the penalty gets divided
    # by sqrt(v_hat) too), which is what AdamW's "decoupled" weight decay
    # was later designed to avoid.
    #
    # Defaults match PyTorch's torch.optim.Adam.
    class Adam < Optimizer
      state_arrays :m, :v

      attr_reader :lr, :beta1, :beta2, :eps, :weight_decay, :t

      # @param params [Array<Tensor>] e.g. model.parameters
      # @param lr [Float] the learning rate
      # @param betas [Array(Float, Float)] the decays of the two moment estimates, each in [0, 1)
      # @param eps [Float] added to sqrt(v_hat)
      # @param weight_decay [Float] the L2 penalty's coefficient
      # @raise [ArgumentError] for betas outside [0, 1) or a negative weight decay
      def initialize(params, lr: 1e-3, betas: [0.9, 0.999], eps: 1e-8, weight_decay: 0.0)
        super(params)
        @beta1, @beta2 = betas
        [@beta1, @beta2].each do |b|
          raise ArgumentError, "betas must be in [0, 1), got #{betas.inspect}" unless b >= 0.0 && b < 1.0
        end
        raise ArgumentError, "weight_decay must be >= 0, got #{weight_decay}" if weight_decay.negative?

        @lr = lr
        @eps = eps
        @weight_decay = weight_decay

        # Step counter, shared by all parameters (used for bias correction).
        @t = 0

        # Moment estimates (native arrays), aligned with @params: nil, for
        # zeros, until a step updates the parameter.
        @m = Array.new(params.size)
        @v = Array.new(params.size)
      end

      # The numbers of the next step, counting it (t): the bias-corrected
      # step size and epsilon (Updates.adam_scalars), from the learning
      # rate (which a scheduler may change) and t; the betas and weight
      # decay.
      #
      # @return [Hash{Symbol => Numeric}]
      def step_hyperparameters
        @t += 1
        Updates.adam_scalars(lr: @lr, beta1: @beta1, beta2: @beta2, eps: @eps, t: @t)
          .merge(beta1: @beta1, beta2: @beta2, weight_decay: @weight_decay)
      end

      private

      # One optimization step (see Optimizer#step), skipping parameters
      # without a gradient.
      def apply_step(hypers)
        each_update(hypers) do |p, grad, i, emitter, scalars|
          bk = p.backend
          type = p.type
          param, @m[i], @v[i] = Updates.adam(
            emitter, operand(p.data, bk, type), operand(grad, bk), operand(@m[i], bk, type), operand(@v[i], bk, type), **scalars
          ).map(&:data)
          p.data = param
        end
      end
    end
  end
end
