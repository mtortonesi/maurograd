require "numo/narray"
require "numo/linalg"
require_relative "../backends"
require_relative "../ext"

module Maurograd
  module Backends
    # CPU backend: Numo::NArray storage, BLAS through Numo::Linalg and the
    # maurograd_ext C extension (convolution, pooling, ReLU, BatchNorm).
    #
    # This is the reference implementation of the backend interface: every
    # backend implements the same methods, with the same semantics, and the
    # cross-backend tests compare the others against this one.
    #
    # Native arrays are Numo arrays, normally Numo::SFloat (float32). Integer
    # arrays (e.g. class labels) are kept as they are. Float64 (DFloat) arrays
    # are not created by Maurograd, but the operations that build new float
    # arrays keep them float64 rather than rounding them to float32 (the
    # gradient checks in the test suite rely on it); the C kernels are
    # float32 only.
    #
    # Note: inside Maurograd::Backends, `Numo` must be written `::Numo`, or
    # Ruby would look for Maurograd::Backends::Numo first.
    module CPU
      module_function

      # The backend's name.
      #
      # @return [Symbol] :cpu
      def backend_name
        :cpu
      end

      # --- Conversion ---------------------------------------------------------

      # Whether x is a native array of this backend.
      #
      # @param x [Object]
      # @return [Boolean]
      def native?(x)
        x.is_a?(::Numo::NArray)
      end

      # Converts host data (Numeric, Array, any Numo array) into a native
      # array. Numo arrays are kept as they are; everything else becomes
      # SFloat.
      #
      # @param x [Numeric, Array, Numo::NArray]
      # @return [native array]
      def from(x)
        native?(x) ? x : ::Numo::SFloat.cast(x)
      end

      # Forces the computation of the given arrays. A no-op here: Numo
      # computes eagerly. (Lazy backends such as MLX need it.)
      #
      # @param arrays [Array<native array>]
      # @return [nil]
      def eval(arrays)
        nil
      end

      # Starts computing the given arrays without waiting for the result.
      # Also a no-op here.
      #
      # @param arrays [Array<native array>]
      # @return [nil]
      def eval_async(arrays)
        nil
      end

      # Copies a native array to host memory, as a Numo array.
      #
      # @param x [native array]
      # @return [Numo::NArray]
      def to_numo(x)
        x
      end

      # The single value of a one-element array, as a Ruby Float.
      #
      # @param x [native array]
      # @return [Float]
      # @raise [ArgumentError] if x has more than one element
      def item(x)
        raise ArgumentError, "item needs a one-element array, got shape #{x.shape.inspect}" unless x.size == 1

        x.to_a.flatten.first.to_f
      end

      # --- Creation and randomness --------------------------------------------

      # A float32 array of zeros.
      #
      # @param shape [Array<Integer>]
      # @return [native array]
      def zeros(shape)
        ::Numo::SFloat.zeros(*shape)
      end

      # A float32 array of ones.
      #
      # @param shape [Array<Integer>]
      # @return [native array]
      def ones(shape)
        ::Numo::SFloat.ones(*shape)
      end

      # Float 0/1 array where each element is 1 with probability keep_prob.
      #
      # @param shape [Array<Integer>]
      # @param keep_prob [Float] in [0, 1]
      # @return [native array]
      def bernoulli(shape, keep_prob)
        ::Numo::SFloat.cast(::Numo::SFloat.new(*shape).rand >= (1.0 - keep_prob))
      end

      # Seeds this backend's random number generator.
      #
      # @param n [Integer]
      # @return [void]
      def seed(n)
        ::Numo::NArray.srand(n)
      end

      # Samples of the standard normal distribution N(0, 1).
      #
      # @param shape [Array<Integer>]
      # @return [native array] float32
      def normal(shape)
        ::Numo::SFloat.new(*shape).rand_norm
      end

      # Samples of the uniform distribution on [0, 1).
      #
      # @param shape [Array<Integer>]
      # @return [native array] float32
      def uniform(shape)
        ::Numo::SFloat.new(*shape).rand
      end

      # --- Shape --------------------------------------------------------------

      # x's elements in a new shape, in row-major order.
      #
      # @param x [native array]
      # @param shape [Array<Integer>] concrete dimensions (no -1)
      # @return [native array]
      def reshape(x, *shape)
        x.reshape(*shape)
      end

      # Permutes axes (all of them must be given, like NumPy's transpose).
      #
      # @param x [native array]
      # @param axes [Array<Integer>] a permutation of 0...x.ndim
      # @return [native array]
      def transpose(x, *axes)
        x.transpose(*axes)
      end

      # Elements start...stop (stop excluded) along `axis`, everything along
      # the other axes. On this backend, a view of x.
      #
      # @param x [native array]
      # @param axis [Integer] non-negative
      # @param start [Integer]
      # @param stop [Integer]
      # @return [native array]
      def slice(x, axis, start, stop)
        index = Array.new(x.ndim, true)
        index[axis] = start...stop
        x[*index]
      end

      # x with `before` zeros in front and `after` zeros at the end of
      # `axis`: the inverse of slice, for its backward pass.
      #
      # @param x [native array]
      # @param axis [Integer] non-negative
      # @param before [Integer]
      # @param after [Integer]
      # @return [native array]
      def pad(x, axis, before, after)
        shape = x.shape.dup
        shape[axis] += before + after
        out = x.class.zeros(*shape)
        index = Array.new(x.ndim, true)
        index[axis] = before...(before + x.shape[axis])
        out[*index] = x
        out
      end

      # Joins arrays of the same shape except along `axis`.
      #
      # @param arrays [Array<native array>]
      # @param axis [Integer] non-negative
      # @return [native array]
      def concat(arrays, axis)
        arrays.first.concatenate(*arrays.drop(1), axis: axis)
      end

      # --- Reductions ---------------------------------------------------------
      #
      # axis: nil reduces over everything and returns a 0-dim array, and so
      # does reducing every axis of a 1-D array (where Numo returns a Ruby
      # Float), so backward passes always get arrays.

      # The sum over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def sum(x, axis: nil, keepdims: false)
        return float_type(x).cast(x.sum) if axis.nil?

        float_type(x).cast(x.sum(axis: axis, keepdims: keepdims))
      end

      # The mean over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def mean(x, axis: nil, keepdims: false)
        return float_type(x).cast(x.mean) if axis.nil?

        float_type(x).cast(x.mean(axis: axis, keepdims: keepdims))
      end

      # The maximum over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def max(x, axis: nil, keepdims: false)
        return float_type(x).cast(x.max) if axis.nil?

        float_type(x).cast(x.max(axis: axis, keepdims: keepdims))
      end

      # --- Elementwise math ---------------------------------------------------

      # e^x, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def exp(x)
        ::Numo::NMath.exp(x)
      end

      # The natural logarithm, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def log(x)
        ::Numo::NMath.log(x)
      end

      # The square root, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def sqrt(x)
        ::Numo::NMath.sqrt(x)
      end

      # log(1 + x), accurate for x near 0 (where log(1 + x) would round 1 + x).
      #
      # @param x [native array]
      # @return [native array]
      def log1p(x)
        ::Numo::NMath.log1p(x)
      end

      # |x|, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def abs(x)
        x.abs
      end

      # Elementwise maximum of two arrays, or of an array and a number.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def maximum(a, b)
        float_type(a, b).maximum(a, b)
      end

      # Elementwise minimum of two arrays, or of an array and a number.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def minimum(a, b)
        float_type(a, b).minimum(a, b)
      end

      # 1.0 where a > b, 0.0 elsewhere: a mask for gradients.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array] float32
      def greater(a, b)
        ::Numo::SFloat.cast(a.gt(b))
      end

      # 1.0 where a >= b, 0.0 elsewhere: a mask for gradients.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array] float32
      def greater_equal(a, b)
        ::Numo::SFloat.cast(a.ge(b))
      end

      # True iff every element is finite (used by Maurograd.debug checks).
      #
      # @param x [native array]
      # @return [Boolean]
      def all_finite?(x)
        flat = ::Numo::SFloat.cast(x).flatten
        !(flat.ne(flat).any? || flat.abs.gt(1e30).any?)
      end

      # --- Linear algebra -----------------------------------------------------

      # 2D matrix product [M, K] x [K, N] -> [M, N].
      #
      # @param a [native array] [M, K]
      # @param b [native array] [K, N]
      # @return [native array] [M, N]
      def matmul(a, b)
        a.dot(b)
      end

      # --- Linear algebra (LAPACK, through numo-linalg-alt) -------------------

      # x with a x = b, for a square [n, n] and b [n] or [n, k]. `a` must be
      # invertible: LAPACK only warns about a singular one.
      #
      # @param a [native array] [n, n]
      # @param b [native array] [n] or [n, k]
      # @return [native array] x, of b's shape
      def solve(a, b)
        ::Numo::Linalg.solve(a, b)
      end

      # The inverse of a square matrix.
      #
      # @param a [native array] [n, n], invertible
      # @return [native array] [n, n]
      def inv(a)
        ::Numo::Linalg.inv(a)
      end

      # log |det a|, as a scalar array: -Infinity for a singular matrix.
      #
      # @param a [native array] [n, n]
      # @return [native array] a scalar
      def logdet(a)
        float_type(a).cast(::Numo::Linalg.slogdet(a)[1])
      end

      # --- Encoding -----------------------------------------------------------

      # Float [N, C] one-hot encoding of integer class indices [N].
      #
      # @param indices [native array, Array<Integer>] [N], in 0...num_classes
      # @param num_classes [Integer] C
      # @return [native array] [N, C]
      # @raise [ArgumentError] for an index out of range
      def one_hot(indices, num_classes)
        idx = ::Numo::Int32.cast(indices)
        n = idx.size
        if n.positive? && (idx.min.negative? || idx.max >= num_classes)
          raise ArgumentError, "class index out of range for C=#{num_classes}"
        end

        out = ::Numo::SFloat.zeros(n, num_classes)
        out[(::Numo::Int32.new(n).seq * num_classes) + idx] = 1.0 unless n.zero?
        out
      end

      # The float type for results computed from the given arrays: DFloat if
      # any of them is DFloat, SFloat otherwise.
      #
      # @param arrays [Array<Object>] native arrays or Numerics
      # @return [Class] Numo::SFloat or Numo::DFloat
      def float_type(*arrays)
        arrays.any?(::Numo::DFloat) ? ::Numo::DFloat : ::Numo::SFloat
      end

      # The C kernels read raw float32 memory, so they need contiguous
      # SFloat arrays; arrays reaching an op may be strided views (e.g. after
      # a transpose) or another dtype (e.g. a DFloat upstream gradient).
      #
      # @param a [Numo::NArray]
      # @return [Numo::SFloat] contiguous
      def contiguous_sfloat(a)
        a = ::Numo::SFloat.cast(a) unless a.is_a?(::Numo::SFloat)
        a.contiguous? ? a : a.copy
      end
    end

    register(:cpu, CPU)
  end
end
