module Maurograd
  module IR
    # Extension ops: each has a decomposition into other ops, which runs
    # wherever a backend has no kernel of its own for it. Decompositions
    # take an op emitter `b` (see OpDef::DSL#decompose).

    # max(x, 0).
    define_op :relu do
      operands :x
      traits :elementwise, :extension
      infer { |x| x }
      decompose { |b, x| b.maximum(x, IR.scalar(b, 0, x)) }
      vjp { |b, g, x| [b.relu_grad(g, x)] }
    end

    # relu's gradient, for the output gradient g: g where x > 0, 0
    # elsewhere. Linear in g; no gradient flows to x (its derivative is 0
    # almost everywhere).
    define_op :relu_grad do
      operands :g, :x
      traits :elementwise, :extension
      dtypes :float
      infer do |g, x|
        raise ArgumentError, "g should have x's type #{x}, got #{g}" unless g == x

        x
      end
      decompose { |b, g, x| b.mul(g, b.greater(x, IR.scalar(b, 0, x))) }
      vjp { |b, gg, _g, x| [b.relu_grad(gg, x), nil] }
    end

    # tanh's gradient, from its result y: g * (1 - y^2). One op instead
    # of the rule's three, as tanh is common in eager graphs.
    define_op :tanh_grad do
      operands :g, :y
      traits :elementwise, :extension
      dtypes :float
      infer do |g, y|
        raise ArgumentError, "g should have y's type #{y}, got #{g}" unless g == y

        y
      end
      decompose { |b, g, y| b.mul(g, b.sub(IR.scalar(b, 1, y), b.mul(y, y))) }
      vjp do |b, gg, g, y|
        [-> { b.tanh_grad(gg, y) }, -> { b.mul(b.mul(gg, g), b.mul(y, IR.scalar(b, -2, y))) }]
      end
    end

    # The logistic function's gradient, from its result y: g * y * (1 - y).
    # One op instead of the rule's three (sigmoid, silu).
    define_op :logistic_grad do
      operands :g, :y
      traits :elementwise, :extension
      dtypes :float
      infer do |g, y|
        raise ArgumentError, "g should have y's type #{y}, got #{g}" unless g == y

        y
      end
      decompose { |b, g, y| b.mul(g, b.mul(y, b.sub(IR.scalar(b, 1, y), y))) }
      vjp do |b, gg, g, y|
        [-> { b.logistic_grad(gg, y) }, -> { b.mul(b.mul(gg, g), b.sub(IR.scalar(b, 1, y), b.mul(y, IR.scalar(b, 2, y)))) }]
      end
    end

    # log(sum(exp(x))) over axes, computed as m + log(sum(exp(x - m))) with
    # m the maximum, so that it does not overflow.
    define_op :logsumexp do
      operands :x
      attribute :axes, :axes, default: nil
      attribute :keepdims, :boolean, default: false
      traits :extension
      dtypes :float
      infer { |x, axes:, keepdims:| x.reduce(axes, keepdims: keepdims) }
      decompose do |b, x, axes:, keepdims:|
        m = b.reduce_max(x, axes: axes, keepdims: true)
        y = b.add(b.log(b.reduce_sum(b.exp(b.sub(x, m)), axes: axes, keepdims: true)), m)
        keepdims ? y : b.reshape(y, shape: x.type.reduce(axes).shape)
      end
      vjp(uses: :output) do |b, g, x, y, axes:, **|
        [b.mul(IR.keep_reduced(b, g, x, axes), b.exp(b.sub(x, IR.keep_reduced(b, y, x, axes))))]
      end
    end

    # x - logsumexp(x) along axis, computed as (x - m) - log(sum(exp(x - m))).
    define_op :log_softmax do
      operands :x
      attribute :axis, :axis, default: -1
      traits :extension
      dtypes :float
      infer { |x, **| x }
      decompose do |b, x, axis:|
        shifted = b.sub(x, b.reduce_max(x, axes: axis, keepdims: true))
        b.sub(shifted, b.log(b.reduce_sum(b.exp(shifted), axes: axis, keepdims: true)))
      end
      vjp(uses: :output) { |b, g, _x, y, axis:| [b.sub(g, b.mul(b.exp(y), b.reduce_sum(g, axes: axis, keepdims: true)))] }
    end

    # Batch normalization of x [N, C, H, W] with the batch's statistics:
    # (x - mean) / sqrt(var + eps) * gamma + beta, with the mean and the
    # (biased) variance of each channel over N, H and W.
    define_op :batchnorm2d do
      operands :x, :gamma, :beta
      attribute :eps, :numeric, default: 1e-5
      traits :extension
      dtypes :float
      infer do |x, gamma, beta, **|
        IR.check_norm(x, gamma, beta, 4)
        x
      end
      decompose do |b, x, gamma, beta, eps:|
        x_hat, = IR.standardize(b, x, [0, 2, 3], eps)
        IR.scale_shift(b, x_hat, gamma, beta)
      end
      vjp { |b, g, x, gamma, _beta, eps:| b.batchnorm2d_grad(g, x, gamma, eps: eps) }
    end

    # batchnorm2d's gradients, for the output gradient g: [dx, dgamma,
    # dbeta]. Recomputes the statistics from x. No gradient rule: second
    # derivatives go through the decomposition.
    define_op :batchnorm2d_grad do
      operands :g, :x, :gamma
      attribute :eps, :numeric, default: 1e-5
      traits :extension
      dtypes :float
      infer do |g, x, gamma, **|
        IR.check_norm(x, gamma, gamma, 4)
        raise ArgumentError, "g should have x's type #{x}, got #{g}" unless g == x

        [x, gamma, gamma]
      end
      decompose do |b, g, x, gamma, eps:|
        axes = [0, 2, 3]
        x_hat, inv_std = IR.standardize(b, x, axes, eps)
        dx_hat = b.mul(g, IR.per_channel(b, gamma, x.shape.size))
        [IR.standardized_grad(b, dx_hat, x_hat, inv_std, axes),
          b.reduce_sum(b.mul(g, x_hat), axes: axes), b.reduce_sum(g, axes: axes)]
      end
    end

    # The statistics of a batch x [N, C, H, W] that batchnorm2d's running
    # statistics are updated with: each channel's mean and unbiased variance
    # (Bessel's correction) over N, H and W. An op of its own so that a
    # backend can take them from what batchnorm2d computed for the same x
    # (see IR::Executor on side data). Its gradient is its decomposition's.
    define_op :batchnorm2d_statistics do
      operands :x
      traits :extension
      dtypes :float
      infer do |x|
        raise ArgumentError, "expects x [N, C, H, W], got #{x}" unless x.rank == 4

        [x.with_shape([x.shape[1]])] * 2
      end
      decompose do |b, x|
        axes = [0, 2, 3]
        count = axes.map { |a| x.shape[a] }.reduce(1, :*)
        mean = IR.mean(b, x, axes)
        centered = b.sub(x, mean)
        var = b.mul(b.reduce_sum(b.mul(centered, centered), axes: axes), IR.scalar(b, 1.0 / [count - 1, 1].max, x))
        [b.reshape(mean, shape: [x.shape[1]]), var]
      end
    end

    # Group normalization of x [N, C, ...]: the channels are split into
    # groups, and each sample's group is standardized over its channels and
    # positions, then scaled by gamma and shifted by beta per channel.
    define_op :group_norm do
      operands :x, :gamma, :beta
      attribute :groups, :integer
      attribute :eps, :numeric, default: 1e-5
      traits :extension
      dtypes :float
      infer do |x, gamma, beta, groups:, **|
        IR.check_norm(x, gamma, beta, nil, groups)
        x
      end
      decompose do |b, x, gamma, beta, groups:, eps:|
        x_hat, = IR.standardize(b, IR.by_group(b, x, groups), [2], eps)
        IR.scale_shift(b, b.reshape(x_hat, shape: x.shape), gamma, beta)
      end
      vjp { |b, g, x, gamma, _beta, groups:, eps:| b.group_norm_grad(g, x, gamma, groups: groups, eps: eps) }
    end

    # group_norm's gradients, for the output gradient g: [dx, dgamma,
    # dbeta]. Recomputes the statistics from x. No gradient rule: second
    # derivatives go through the decomposition.
    define_op :group_norm_grad do
      operands :g, :x, :gamma
      attribute :groups, :integer
      attribute :eps, :numeric, default: 1e-5
      traits :extension
      dtypes :float
      infer do |g, x, gamma, groups:, **|
        IR.check_norm(x, gamma, gamma, nil, groups)
        raise ArgumentError, "g should have x's type #{x}, got #{g}" unless g == x

        [x, gamma, gamma]
      end
      decompose do |b, g, x, gamma, groups:, eps:|
        x_hat_g, inv_std = IR.standardize(b, IR.by_group(b, x, groups), [2], eps)
        x_hat = b.reshape(x_hat_g, shape: x.shape)
        dx_hat = IR.by_group(b, b.mul(g, IR.per_channel(b, gamma, x.shape.size)), groups)
        dx = b.reshape(IR.standardized_grad(b, dx_hat, x_hat_g, inv_std, [2]), shape: x.shape)
        axes = (0...x.shape.size).to_a - [1]
        [dx, b.reduce_sum(b.mul(g, x_hat), axes: axes), b.reduce_sum(g, axes: axes)]
      end
    end

    # Helpers for decompositions: each takes an op emitter and its values.
    class << self
      # @param b [Builder] an op emitter
      # @param value [Numeric]
      # @param like [Value] gives the dtype
      # @return [Value] a scalar constant
      # @private
      def scalar(b, value, like) = b.constant(value: value, dtype: like.dtype)

      # The mean over axes, keeping them (size 1).
      #
      # @private
      def mean(b, x, axes)
        count = axes.map { |a| x.shape[a] }.reduce(1, :*)
        b.mul(b.reduce_sum(x, axes: axes, keepdims: true), scalar(b, 1.0 / count, x))
      end

      # x standardized over axes: [(x - mean) * inv_std, inv_std], with
      # inv_std = 1 / sqrt(biased var + eps) (keepdims).
      #
      # @private
      def standardize(b, x, axes, eps)
        centered = b.sub(x, mean(b, x, axes))
        inv_std = b.pow(b.add(mean(b, b.mul(centered, centered), axes), scalar(b, eps, x)), exponent: -0.5)
        [b.mul(centered, inv_std), inv_std]
      end

      # The gradient of a standardization (see #standardize) with respect
      # to its input, from the gradient with respect to x_hat:
      # inv_std / n * (n dx_hat - sum(dx_hat) - x_hat sum(dx_hat x_hat)).
      #
      # @private
      def standardized_grad(b, dx_hat, x_hat, inv_std, axes)
        count = axes.map { |a| x_hat.shape[a] }.reduce(1, :*)
        sum = ->(v) { b.reduce_sum(v, axes: axes, keepdims: true) }
        inner = b.sub(b.sub(b.mul(dx_hat, scalar(b, count, dx_hat)), sum.call(dx_hat)), b.mul(x_hat, sum.call(b.mul(dx_hat, x_hat))))
        b.mul(inner, b.mul(inv_std, scalar(b, 1.0 / count, inv_std)))
      end

      # A [C] vector reshaped to [1, C, 1, ...] (rank `rank`), to broadcast
      # over channels.
      #
      # @private
      def per_channel(b, v, rank) = b.reshape(v, shape: [1, v.shape[0], *Array.new(rank - 2, 1)])

      # x_hat * gamma + beta, per channel.
      #
      # @private
      def scale_shift(b, x_hat, gamma, beta)
        rank = x_hat.shape.size
        b.add(b.mul(x_hat, per_channel(b, gamma, rank)), per_channel(b, beta, rank))
      end

      # x [N, C, ...] as [N, groups, rest].
      #
      # @private
      def by_group(b, x, groups)
        b.reshape(x, shape: [x.shape[0], groups, x.shape.reduce(1, :*) / (x.shape[0] * groups)])
      end

      # Checks a normalization's operand types: x [N, C, ...] (of the given
      # rank, if any), gamma and beta [C], and C divisible by groups.
      #
      # @return [void]
      # @raise [ArgumentError]
      # @private
      def check_norm(x, gamma, beta, rank, groups = 1)
        Type.common_dtype(x, gamma, beta)
        rank_ok = rank ? x.rank == rank : x.rank >= 2
        unless rank_ok && gamma.shape == [x.shape[1]] && beta.shape == gamma.shape
          raise ArgumentError, "expects x [N, C#{", H, W" if rank == 4}#{", ..." unless rank}], gamma [C] and beta [C], " \
            "got #{x}, #{gamma} and #{beta}"
        end
        raise ArgumentError, "groups must be positive, got #{groups}" unless groups.positive?
        raise ArgumentError, "#{x.shape[1]} channels do not split into #{groups} groups" unless (x.shape[1] % groups).zero?
      end
    end
  end
end
