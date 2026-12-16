module Maurograd
  module IR
    # Reductions over axes: the sum and the maximum.
    #
    # axes: nil (every axis), an Integer or an Array of them; negative axes
    # count from the end. Normalized to a sorted Array of non-negative axes.
    # keepdims: keep the reduced axes, with size 1.
    %i[reduce_sum reduce_max].each do |name|
      define_op name do
        operands :x
        attribute :axes, :axes, default: nil
        attribute :keepdims, :boolean, default: false
        infer { |x, axes:, keepdims:| x.reduce(axes, keepdims: keepdims) }
      end
    end
  end
end
