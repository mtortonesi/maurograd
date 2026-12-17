module Maurograd
  module IR
    # Linear algebra, on floating-point matrices.

    # The product of [m, k] and [k, n] matrices: [m, n]. With transpose_a
    # (transpose_b), a (b) is taken transposed, as BLAS's gemm does:
    # matmul(x, w, transpose_b: true) is x w^T for w [n, k]. Gradients are
    # then single products too, with no transposes of their own: a linear
    # layer's weight gradient is g^T x, computed as such.
    define_op :matmul do
      operands :a, :b
      attribute :transpose_a, :boolean, default: false
      attribute :transpose_b, :boolean, default: false
      dtypes :float
      infer do |a, b, transpose_a:, transpose_b:|
        dtype = Type.common_dtype(a, b)
        m, k = transpose_a ? a.shape.reverse : a.shape
        k_b, n = transpose_b ? b.shape.reverse : b.shape
        unless a.rank == 2 && b.rank == 2 && k == k_b
          raise ArgumentError, "expects #{transpose_a ? "[k, m]" : "[m, k]"} and #{transpose_b ? "[n, k]" : "[k, n]"} matrices, got #{a} and #{b}"
        end

        Type.new(shape: [m, n], dtype: dtype)
      end
      # For c = op(a) op(b): d op(a) = g op(b)^T and d op(b) = op(a)^T g,
      # transposed back where a (b) was taken transposed.
      vjp do |bld, g, a, b, transpose_a:, transpose_b:|
        [-> { transpose_a ? bld.matmul(b, g, transpose_a: transpose_b, transpose_b: true) : bld.matmul(g, b, transpose_b: !transpose_b) },
          -> { transpose_b ? bld.matmul(g, a, transpose_a: true, transpose_b: transpose_a) : bld.matmul(a, g, transpose_a: !transpose_a) }]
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
      # db = solve(a^T, g); da = -db x^T.
      vjp(uses: :output) do |bld, g, a, _b, x|
        db = bld.solve(IR.t(bld, a), g)
        as_matrix = ->(v) { (v.shape.size == 1) ? bld.reshape(v, shape: [v.shape[0], 1]) : v }
        [bld.neg(bld.matmul(as_matrix.call(db), IR.t(bld, as_matrix.call(x)))), db]
      end
    end

    # The inverse of a square, invertible matrix.
    define_op :inv do
      operands :a
      dtypes :float
      infer { |a| IR.square!(a) }
      # da = -y^T g y^T.
      vjp(uses: :output) do |b, g, _a, y|
        yt = IR.t(b, y)
        [b.neg(b.matmul(b.matmul(yt, g), yt))]
      end
    end

    # log |det a|, a scalar, for a square matrix (-Infinity if singular).
    define_op :logdet do
      operands :a
      dtypes :float
      infer { |a| IR.square!(a).with_shape([]) }
      # da = g (a^-1)^T.
      vjp { |b, g, a| [b.mul(IR.t(b, b.inv(a)), g)] }
    end

    class << self
      # The transpose of a matrix.
      #
      # @private
      def t(b, m) = b.transpose(m, perm: [1, 0])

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
