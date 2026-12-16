module Maurograd
  module IR
    # Ops that create values, or change their dtype.

    # A scalar constant (it broadcasts against anything). i32 constants
    # take Integer values.
    define_op :constant do
      attribute :value, :numeric
      attribute :dtype, :dtype, default: :f32
      traits :non_differentiable
      infer do |value:, dtype:|
        raise ArgumentError, "an i32 constant needs an Integer, got #{value.inspect}" if dtype == :i32 && !value.is_a?(Integer)

        Type.new(shape: [], dtype: dtype)
      end
    end

    # One-hot encoding of i32 class indices (in 0...num_classes, checked by
    # the kernels): indices' shape plus a last axis of size num_classes.
    define_op :one_hot do
      operands :indices
      attribute :num_classes, :integer
      attribute :dtype, :dtype, default: :f32
      traits :non_differentiable
      infer do |indices, num_classes:, dtype:|
        raise ArgumentError, "expects i32 indices, got #{indices}" unless indices.dtype == :i32
        raise ArgumentError, "num_classes must be positive, got #{num_classes}" unless num_classes.positive?

        Type.new(shape: [*indices.shape, num_classes], dtype: dtype)
      end
    end

    # The values in another dtype (floats to i32 truncate toward zero).
    define_op :cast do
      operands :x
      attribute :dtype, :dtype
      infer { |x, dtype:| Type.new(shape: x.shape, dtype: dtype) }
      # Back to x's dtype; no gradient for integer x.
      vjp { |b, g, x, **| [x.type.float? ? b.cast(g, dtype: x.dtype) : nil] }
    end
  end
end
