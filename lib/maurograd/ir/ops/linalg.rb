module Maurograd
  module IR
    # Linear algebra, on floating-point matrices.

    # The product of [m, k] and [k, n] matrices: [m, n].
    define_op :matmul do
      operands :a, :b
      dtypes :float
      infer do |a, b|
        dtype = Type.common_dtype(a, b)
        unless a.rank == 2 && b.rank == 2 && a.shape[1] == b.shape[0]
          raise ArgumentError, "expects [m, k] and [k, n] matrices, got #{a} and #{b}"
        end

        Type.new(shape: [a.shape[0], b.shape[1]], dtype: dtype)
      end
    end

    # x with a x = b, for a square, invertible a [n, n] and b [n] or [n, k].
    define_op :solve do
      operands :a, :b
      dtypes :float
      infer do |a, b|
        Type.common_dtype(a, b)
        IR.square!(a)
        n = a.shape[0]
        raise ArgumentError, "needs b of shape [#{n}] or [#{n}, k], got #{b}" unless [1, 2].include?(b.rank) && b.shape[0] == n

        b
      end
    end

    # The inverse of a square, invertible matrix.
    define_op :inv do
      operands :a
      dtypes :float
      infer { |a| IR.square!(a) }
    end

    # log |det a|, a scalar, for a square matrix (-Infinity if singular).
    define_op :logdet do
      operands :a
      dtypes :float
      infer { |a| IR.square!(a).with_shape([]) }
    end

    class << self
      # @param type [Type]
      # @return [Type] the type, if it is a square matrix's
      # @raise [ArgumentError] otherwise
      # @private
      def square!(type)
        raise ArgumentError, "needs a square matrix, got #{type}" unless type.rank == 2 && type.shape[0] == type.shape[1]

        type
      end
    end
  end
end
