module Maurograd
  module IR
    # Reductions over axes: the sum and the maximum.
    #
    # axes: nil (every axis), an Integer or an Array of them; negative axes
    # count from the end. Normalized to a sorted Array of non-negative axes.
    # keepdims: keep the reduced axes, with size 1.
    #
    # Gradients: the sum's goes back to every element it summed; the
    # maximum's is shared equally by the elements that tie for it.
    define_op :reduce_sum do
      operands :x
      attribute :axes, :axes, default: nil
      attribute :keepdims, :boolean, default: false
      infer { |x, axes:, keepdims:| x.reduce(axes, keepdims: keepdims) }
      vjp { |b, g, x, axes:, **| [b.broadcast_to(IR.keep_reduced(b, g, x, axes), shape: x.shape)] }
    end

    define_op :reduce_max do
      operands :x
      attribute :axes, :axes, default: nil
      attribute :keepdims, :boolean, default: false
      infer { |x, axes:, keepdims:| x.reduce(axes, keepdims: keepdims) }
      vjp(uses: :output) do |b, g, x, y, axes:, **|
        winners = b.greater_equal(x, IR.keep_reduced(b, y, x, axes))
        share = b.div(winners, b.reduce_sum(winners, axes: axes, keepdims: true))
        [b.mul(share, IR.keep_reduced(b, g, x, axes))]
      end
    end

    class << self
      # A reduction's result (or gradient) with the reduced axes of x kept,
      # with size 1, so that it broadcasts against x.
      #
      # @private
      def keep_reduced(b, v, x, axes)
        shape = x.shape.each_with_index.map { |d, i| axes.include?(i) ? 1 : d }
        (v.shape == shape) ? v : b.reshape(v, shape: shape)
      end
    end
  end
end
