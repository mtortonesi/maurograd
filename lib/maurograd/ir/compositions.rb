module Maurograd
  module IR
    # The Ruby compositions: operations built from other ops, with no IR op
    # of their own (no registry entry, no kernel, no gradient rule; their
    # gradients come from the ops they use). Like decompositions and
    # gradient rules, they are written against an op emitter `b` (an
    # IR::Builder today; in A2 also the eager engine), so that one
    # definition serves eager execution and tracing alike. A2 makes the
    # Tensor methods and the losses call these.
    #
    # Each takes the emitter, its values and keyword options, and returns a
    # value (chunk, batchnorm2d_statistics: an Array of them). Options are
    # validated with the messages of today's Tensor methods.
    module Compositions
      module_function

      # The mean over all elements, or over the given axes.
      #
      # @param b [Builder] an op emitter
      # @param x [Value]
      # @param axis [Integer, Array<Integer>, nil] the axes to average over; all if nil
      # @param keepdims [Boolean]
      # @return [Value]
      def mean(b, x, axis: nil, keepdims: false)
        sum = b.reduce_sum(x, axes: axis, keepdims: keepdims)
        count = x.type.size / [sum.type.size, 1].max
        b.mul(sum, IR.scalar(b, 1.0 / count, x))
      end

      # 1 / (1 + e^-x): the logistic op.
      #
      # @param b [Builder]
      # @param x [Value]
      # @return [Value]
      def sigmoid(b, x) = b.logistic(x)

      # x * sigmoid(x).
      #
      # @param b [Builder]
      # @param x [Value]
      # @return [Value]
      def silu(b, x) = b.mul(x, b.logistic(x))

      # log(1 + e^x), as max(x, 0) + log1p(e^-|x|), which doesn't overflow,
      # with max(x, 0) written (x + |x|) / 2: the kinks of |x| then cancel
      # out, and the gradient is sigmoid(x) at 0 too (1/2; |x|'s gradient
      # is 0 there).
      #
      # @param b [Builder]
      # @param x [Value]
      # @return [Value]
      def softplus(b, x)
        abs = b.abs(x)
        b.add(b.mul(b.add(x, abs), IR.scalar(b, 0.5, x)), log1p_exp_neg(b, abs))
      end

      # log(sigmoid(x)), as min(x, 0) - log1p(e^-|x|), which doesn't
      # underflow, with min(x, 0) written (x - |x|) / 2 (see #softplus):
      # the gradient is sigmoid(-x) everywhere.
      #
      # @param b [Builder]
      # @param x [Value]
      # @return [Value]
      def log_sigmoid(b, x)
        abs = b.abs(x)
        b.sub(b.mul(b.sub(x, abs), IR.scalar(b, 0.5, x)), log1p_exp_neg(b, abs))
      end

      # x for x > 0, negative_slope * x otherwise: x times a mask (whose
      # comparison passes no gradient), so the gradient is the mask.
      #
      # @param b [Builder]
      # @param x [Value]
      # @param negative_slope [Numeric]
      # @return [Value]
      def leaky_relu(b, x, negative_slope: 0.01)
        positive = b.greater(x, IR.scalar(b, 0, x))
        negative = b.sub(IR.scalar(b, 1, x), positive)
        b.mul(x, b.add(positive, b.mul(negative, IR.scalar(b, Float(negative_slope), x))))
      end

      # x clipped to [min, max] (either may be nil). The gradient passes
      # where min <= x <= max, bounds included, as in PyTorch: maximum and
      # minimum give ties to their right-hand operand, here x.
      #
      # @param b [Builder]
      # @param x [Value]
      # @param min [Numeric, nil]
      # @param max [Numeric, nil]
      # @return [Value]
      # @raise [ArgumentError] without bounds, or with min > max
      def clamp(b, x, min: nil, max: nil)
        raise ArgumentError, "clamp needs a min:, a max:, or both" if min.nil? && max.nil?
        raise ArgumentError, "clamp needs min <= max, got #{min} and #{max}" if min && max && min > max

        y = min ? b.maximum(IR.scalar(b, min.to_f, x), x) : x
        max ? b.minimum(IR.scalar(b, max.to_f, x), y) : y
      end

      # Probabilities along axis: exp(log_softmax(x)).
      #
      # @param b [Builder]
      # @param x [Value]
      # @param axis [Integer]
      # @return [Value]
      def softmax(b, x, axis: -1) = b.exp(b.log_softmax(x, axis: axis))

      # The convolution of x [N, C, H, W] with w [Cout, C, KH, KW], plus
      # bias [Cout] (or nil) per output channel.
      #
      # @param b [Builder]
      # @param x [Value]
      # @param w [Value]
      # @param bias [Value, nil]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [Value] [N, Cout, OH, OW]
      def conv2d(b, x, w, bias = nil, stride: 1, padding: 0)
        add_channel_bias(b, b.conv2d(x, w, stride: stride, padding: padding), bias)
      end

      # The transposed convolution of x [N, Cin, H, W] with w [Cin, Cout,
      # KH, KW], plus bias [Cout] (or nil) per output channel.
      #
      # @param b [Builder]
      # @param x [Value]
      # @param w [Value]
      # @param bias [Value, nil]
      # @param stride [Integer]
      # @param padding [Integer]
      # @param output_padding [Integer, Array<Integer>]
      # @return [Value] [N, Cout, OH, OW]
      def conv_transpose2d(b, x, w, bias = nil, stride: 1, padding: 0, output_padding: 0)
        add_channel_bias(b, b.conv_transpose2d(x, w, stride: stride, padding: padding, output_padding: output_padding), bias)
      end

      # x w^T + bias, for x [N, In], w [Out, In] and bias [Out] (or nil).
      #
      # @param b [Builder]
      # @param x [Value]
      # @param w [Value]
      # @param bias [Value, nil]
      # @return [Value] [N, Out]
      # @raise [ArgumentError] if x's last dimension isn't w's In
      def linear(b, x, w, bias = nil)
        unless x.shape[-1] == w.shape[1]
          raise ArgumentError, "Linear: input last dim #{x.shape[-1]} must match weight In #{w.shape[1]}"
        end

        y = b.matmul(x, w, transpose_b: true)
        bias ? b.add(y, bias) : y
      end

      # [N, d1, ..., dk] -> [N, d1 * ... * dk].
      #
      # @param b [Builder]
      # @param x [Value] of rank >= 1
      # @return [Value]
      def flatten(b, x)
        raise ArgumentError, "Flatten expects at least 1 dimension" if x.shape.empty?

        b.reshape(x, shape: [x.shape[0], x.type.size / x.shape[0]])
      end

      # Swaps two axes (today's Tensor#transpose).
      #
      # @param b [Builder]
      # @param x [Value]
      # @param ax0 [Integer]
      # @param ax1 [Integer]
      # @return [Value]
      def swapaxes(b, x, ax0 = -2, ax1 = -1)
        rank = x.shape.size
        i, j = [ax0, ax1].map { |a| OpDef.normalize_axis(a, rank) }
        perm = (0...rank).to_a
        perm[i], perm[j] = perm[j], perm[i]
        b.transpose(x, perm: perm)
      end

      # n consecutive slices along axis, of equal size (the last smaller if
      # the size isn't a multiple of n, so there may be fewer than n).
      #
      # @param b [Builder]
      # @param x [Value]
      # @param n [Integer] positive
      # @param axis [Integer]
      # @return [Array<Value>]
      # @raise [ArgumentError] for a non-positive n or an axis out of range
      def chunk(b, x, n, axis: 0)
        raise ArgumentError, "chunk needs a positive number of parts, got #{n.inspect}" unless n.is_a?(Integer) && n.positive?

        axis = OpDef.normalize_axis(axis, x.shape.size)
        size = x.shape[axis]
        step = (size + n - 1) / n
        (0...size).step(step).map { |start| b.slice(x, axis: axis, start: start, stop: [start + step, size].min) }
      end

      # Nearest-neighbor upsampling, [N, C, H, W] -> [N, C, H s, W s]: each
      # pixel broadcast to an s x s block (no multiplication by ones). Its
      # gradient sums each block back into its pixel.
      #
      # @param b [Builder]
      # @param x [Value] [N, C, H, W]
      # @param scale [Integer] positive
      # @return [Value]
      # @raise [ArgumentError] unless x is 4-dimensional and scale a positive Integer
      def upsample2d(b, x, scale = 2)
        raise ArgumentError, "upsample2d expects an NCHW tensor, got #{x.shape.inspect}" unless x.shape.size == 4
        raise ArgumentError, "scale must be a positive Integer, got #{scale.inspect}" unless scale.is_a?(Integer) && scale.positive?

        n, c, h, w = x.shape
        blocks = b.broadcast_to(b.reshape(x, shape: [n, c, h, 1, w, 1]), shape: [n, c, h, scale, w, scale])
        b.reshape(blocks, shape: [n, c, h * scale, w * scale])
      end

      # Inverted dropout: each element zeroed with probability p, the others
      # scaled by 1 / (1 - p). The identity when not training or p is 0.
      #
      # @param b [Builder]
      # @param x [Value] floating point
      # @param p [Numeric] in [0, 1]
      # @param training [Boolean]
      # @return [Value]
      # @raise [ArgumentError] for p outside [0, 1]
      def dropout(b, x, p: 0.5, training: true)
        unless p.is_a?(Numeric) && p >= 0.0 && p <= 1.0
          raise ArgumentError, "dropout probability must be in [0, 1], got #{p.inspect}"
        end
        return x if !training || p == 0.0
        return b.mul(x, IR.scalar(b, 0, x)) if p >= 1.0

        keep = b.random_bernoulli(shape: x.shape, p: 1.0 - p, dtype: x.dtype)
        b.mul(x, b.mul(keep, IR.scalar(b, 1.0 / (1.0 - p), x)))
      end

      # Batch normalization in eval mode: by the running statistics (fixed
      # [C] values) instead of the batch's.
      #
      # @param b [Builder]
      # @param x [Value] [N, C, H, W]
      # @param gamma [Value] [C]
      # @param beta [Value] [C]
      # @param running_mean [Value] [C]
      # @param running_var [Value] [C]
      # @param eps [Numeric]
      # @return [Value] of x's type
      def batchnorm2d_eval(b, x, gamma, beta, running_mean, running_var, eps: 1e-5)
        mean = IR.per_channel(b, running_mean, 4)
        inv_std = b.pow(b.add(IR.per_channel(b, running_var, 4), IR.scalar(b, eps, x)), exponent: -0.5)
        IR.scale_shift(b, b.mul(b.sub(x, mean), inv_std), gamma, beta)
      end

      # A batch's per-channel statistics, for the running statistics' update
      # (under no_grad, in A2): the mean and the unbiased variance (Bessel's
      # correction), as Layers::BatchNorm2D uses them.
      #
      # @param b [Builder]
      # @param x [Value] [N, C, H, W]
      # @return [Array(Value, Value)] mean [C], var [C]
      def batchnorm2d_statistics(b, x)
        axes = [0, 2, 3]
        count = axes.map { |a| x.shape[a] }.reduce(1, :*)
        mean = IR.mean(b, x, axes)
        centered = b.sub(x, mean)
        var = b.mul(b.reduce_sum(b.mul(centered, centered), axes: axes), IR.scalar(b, 1.0 / [count - 1, 1].max, x))
        [b.reshape(mean, shape: [x.shape[1]]), var]
      end

      # The losses. Their gradients come from the ops they use, in place of
      # today's hand-written backward passes.

      # The mean of (pred - target)^2.
      #
      # @param b [Builder]
      # @param pred [Value]
      # @param target [Value] of pred's shape
      # @return [Value] a scalar
      # @raise [ArgumentError] for different shapes
      def mse(b, pred, target)
        same_shape!("MSE", "pred", pred, target)
        diff = b.sub(pred, target)
        mean(b, b.mul(diff, diff))
      end

      # Binary cross-entropy of probabilities: the mean of
      # -(y log(p + eps) + (1 - y) log(1 - p + eps)).
      #
      # @param b [Builder]
      # @param pred [Value] probabilities
      # @param target [Value] of pred's shape
      # @param eps [Numeric]
      # @return [Value] a scalar
      # @raise [ArgumentError] for different shapes
      def bce(b, pred, target, eps: 1e-8)
        same_shape!("BCE", "pred", pred, target)
        one = IR.scalar(b, 1, pred)
        eps = IR.scalar(b, eps, pred)
        positive = b.mul(target, b.log(b.add(pred, eps)))
        negative = b.mul(b.sub(one, target), b.log(b.add(b.sub(one, pred), eps)))
        b.neg(mean(b, b.add(positive, negative)))
      end

      # Binary cross-entropy of logits z, without overflow: softplus(z) - y z
      # (see #softplus: the gradient is sigmoid(z) - y everywhere, 0
      # included), averaged (reduction :mean) or summed.
      #
      # @param b [Builder]
      # @param logits [Value]
      # @param target [Value] of the logits' shape
      # @param reduction [Symbol] :mean or :sum
      # @return [Value] a scalar
      # @raise [ArgumentError] for different shapes or an unknown reduction
      def bce_with_logits(b, logits, target, reduction: :mean)
        unless %i[mean sum].include?(reduction)
          raise ArgumentError, "reduction must be one of #{%i[mean sum].inspect}, got #{reduction.inspect}"
        end

        same_shape!("BCEWithLogits", "logits", logits, target)
        per_element = b.sub(softplus(b, logits), b.mul(target, logits))
        (reduction == :mean) ? mean(b, per_element) : b.reduce_sum(per_element)
      end

      # Cross-entropy of logits [N, C] against class indices [N] (i32) or
      # probabilities [N, C]: -sum(target log_softmax(logits)) / N.
      #
      # @param b [Builder]
      # @param logits [Value] [N, C]
      # @param target [Value] [N] i32, or [N, C] of the logits' dtype
      # @return [Value] a scalar
      # @raise [ArgumentError] for shapes that don't match
      def cross_entropy_with_logits(b, logits, target)
        raise ArgumentError, "CrossEntropyWithLogits expects logits [N,C], got #{logits.shape.inspect}" unless logits.shape.size == 2

        n, c = logits.shape
        case target.shape.size
        when 1
          raise ArgumentError, "Target [N] must match logits N=#{n}, got #{target.shape.inspect}" unless target.shape[0] == n

          target = b.one_hot(target, num_classes: c, dtype: logits.dtype)
        when 2
          raise ArgumentError, "Target [N,C] must match logits [#{n},#{c}], got #{target.shape.inspect}" unless target.shape == [n, c]
        else
          raise ArgumentError, "Target must be [N] indices or [N,C] one-hot/probs, got #{target.shape.inspect}"
        end
        total = b.reduce_sum(b.mul(target, b.log_softmax(logits, axis: 1)))
        b.mul(total, IR.scalar(b, -1.0 / n, logits))
      end

      # log1p(e^-|x|).
      #
      # @private
      def log1p_exp_neg(b, abs) = b.log1p(b.exp(b.neg(abs)))

      # y [N, C, ...] plus bias [C] (or nil) along the channels.
      def add_channel_bias(b, y, bias)
        return y unless bias
        raise ArgumentError, "bias should have shape [#{y.shape[1]}], got #{bias.shape.inspect}" unless bias.shape == [y.shape[1]]

        b.add(y, b.reshape(bias, shape: [1, y.shape[1]] + [1] * (y.shape.size - 2)))
      end

      # @private
      def same_shape!(loss, what, x, target)
        return if x.shape == target.shape

        raise ArgumentError, "#{loss} expects #{what} and target of the same shape, got #{x.shape.inspect} and #{target.shape.inspect}"
      end
    end
  end
end
