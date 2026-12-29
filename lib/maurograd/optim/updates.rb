module Maurograd
  module Optim
    # The optimizers' update rules as pure functions on an op emitter
    # (the same interface as IR::Compositions): each takes a parameter, its
    # gradient and its state, and returns the new parameter and state
    # without modifying anything. Optimizer classes run them eagerly on
    # Tensors; given an IR::Builder they build the update into an IR
    # function, so that a whole training step, update included, can be
    # traced.
    #
    # Hyperparameters are Ruby numbers (made constants of the parameter's
    # dtype) or scalar values of that dtype. The optimizers pass values,
    # made once per step for all their parameters; in a traced function,
    # the ones that change from step to step (the learning rate, Adam's
    # bias-corrected step size) can be inputs instead of constants.
    module Updates
      module_function

      # Stochastic gradient descent, with optional weight decay and
      # momentum (PyTorch's formulation, see SGD):
      #
      #   g = grad + weight_decay * param
      #   velocity' = momentum * velocity + g   (g itself on the first step)
      #   param' = param - lr * velocity'       (lr * g without momentum)
      #
      # Weight decay and momentum apply when they are values, or numbers
      # above 0.
      #
      # @param b [IR::Builder, Eager::Emitter]
      # @param param [Value, Tensor]
      # @param grad [Value, Tensor] of param's type
      # @param velocity [Value, Tensor, nil] nil on the first step
      # @param lr [Numeric, Value, Tensor]
      # @param momentum [Numeric, Value, Tensor] 0 for none
      # @param weight_decay [Numeric, Value, Tensor]
      # @return [Array(Value, Value)] param', velocity' (nil without momentum)
      def sgd(b, param, grad, velocity = nil, lr:, momentum: 0.0, weight_decay: 0.0)
        g = decayed(b, param, grad, weight_decay)
        if active?(momentum)
          g = velocity ? b.add(b.mul(velocity, hyper(b, momentum, param)), g) : g
          velocity = g
        else
          velocity = nil
        end
        [b.sub(param, b.mul(g, hyper(b, lr, param))), velocity]
      end

      # Adam (see Adam), with weight decay as an L2 penalty and the bias
      # corrections folded into the step size and eps, as PyTorch computes
      # it:
      #
      #   g = grad + weight_decay * param
      #   m' = beta1 * m + (1 - beta1) * g
      #   v' = beta2 * v + (1 - beta2) * g^2
      #   param' = param - step_size * m' / (sqrt(v') + eps)
      #
      # where, at step t, step_size = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
      # and eps is Adam's eps times sqrt(1 - beta2^t): the same as
      # lr * m_hat / (sqrt(v_hat) + eps), with one operation less. See
      # Updates.adam_scalars.
      #
      # 1 - beta1 and 1 - beta2 are operands of their own, for precision:
      # subtracted in float32, 1 - 0.999 is wrong by 1.3e-5 of its value,
      # an error v' (and so every step's size) would carry.
      #
      # @param b [IR::Builder, Eager::Emitter]
      # @param param [Value, Tensor]
      # @param grad [Value, Tensor] of param's type
      # @param m [Value, Tensor, nil] the first moment: nil on the first
      #   step, for zeros
      # @param v [Value, Tensor, nil] the second moment: nil on the first
      #   step, for zeros
      # @param step_size [Numeric, Value, Tensor]
      # @param eps [Numeric, Value, Tensor] bias-corrected
      # @param beta1 [Numeric, Value, Tensor]
      # @param beta2 [Numeric, Value, Tensor]
      # @param one_minus_beta1 [Numeric, Value, Tensor, nil] nil to compute
      #   it from beta1: exactly for a number, in its own dtype for a value
      # @param one_minus_beta2 [Numeric, Value, Tensor, nil] likewise
      # @param weight_decay [Numeric, Value, Tensor]
      # @return [Array(Value, Value, Value)] param', m', v'
      def adam(b, param, grad, m, v, step_size:, eps:, beta1:, beta2:, one_minus_beta1: nil, one_minus_beta2: nil, weight_decay: 0.0)
        g = decayed(b, param, grad, weight_decay)
        m = moment(b, m, g, beta1, one_minus_beta1, param)
        v = moment(b, v, b.mul(g, g), beta2, one_minus_beta2, param)
        denom = b.add(b.sqrt(v), hyper(b, eps, param))
        [b.sub(param, b.div(b.mul(m, hyper(b, step_size, param)), denom)), m, v]
      end

      # Adam's scalars at step t (counted from 1), computed in double
      # precision: the step size, the bias-corrected eps, 1 - beta1 and
      # 1 - beta2.
      #
      # @param lr [Float]
      # @param beta1 [Float]
      # @param beta2 [Float]
      # @param eps [Float]
      # @param t [Integer]
      # @return [Hash{Symbol => Float}] step_size:, eps:, one_minus_beta1:,
      #   one_minus_beta2:
      def adam_scalars(lr:, beta1:, beta2:, eps:, t:)
        sqrt_bc2 = Math.sqrt(1.0 - (beta2**t))
        {step_size: lr * sqrt_bc2 / (1.0 - (beta1**t)), eps: eps * sqrt_bc2, one_minus_beta1: 1.0 - beta1, one_minus_beta2: 1.0 - beta2}
      end

      # An exponential moving average's update (see EMA):
      #
      #   average' = decay * average + (1 - decay) * param
      #
      # @param b [IR::Builder, Eager::Emitter]
      # @param average [Value, Tensor]
      # @param param [Value, Tensor] of average's type
      # @param decay [Numeric, Value, Tensor]
      # @return [Value, Tensor] average'
      def ema(b, average, param, decay:) = moving_average(b, average, param, decay, average)

      # A hyperparameter as an operand: a number becomes a constant of
      # like's dtype, a value is used as it is.
      #
      # @private
      def hyper(b, x, like) = x.is_a?(Numeric) ? b.constant(value: x.to_f, dtype: like.dtype) : x

      # Whether an optional term applies: a value, or a number above 0.
      #
      # @private
      def active?(x) = !x.is_a?(Numeric) || x > 0

      # Adam's moving averages: beta * average + (1 - beta) * x, computed as
      # average + (x - average) * one_minus_beta, which takes one product
      # fewer; one_minus_beta * x for a nil average (zeros).
      #
      # @private
      def moment(b, average, x, beta, one_minus_beta, like)
        one_minus_beta ||= beta.is_a?(Numeric) ? 1.0 - beta : b.sub(hyper(b, 1.0, like), beta)
        one_minus_beta = hyper(b, one_minus_beta, like)
        return b.mul(x, one_minus_beta) unless average

        b.add(average, b.mul(b.sub(x, average), one_minus_beta))
      end

      # decay * average + (1 - decay) * x, computed as
      # decay * (average - x) + x, which needs decay alone (one constant,
      # or the caller's value); (1 - decay) * x, as x - decay * x, for a
      # nil average (zeros).
      #
      # @private
      def moving_average(b, average, x, decay, like)
        decay = hyper(b, decay, like)
        return b.sub(x, b.mul(x, decay)) unless average

        b.add(b.mul(b.sub(average, x), decay), x)
      end

      # The gradient with the L2 penalty's: grad + weight_decay * param.
      #
      # @private
      def decayed(b, param, grad, weight_decay)
        return grad unless active?(weight_decay)

        b.add(grad, b.mul(param, hyper(b, weight_decay, param)))
      end
    end
  end
end
