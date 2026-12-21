require_relative "../backends"
require_relative "../cpu_array"

module Maurograd
  module Backends
    # CPU backend: Maurograd::CPU::Array storage and the maurograd_cpu C
    # extension's kernels (elementwise math, reductions, BLAS and LAPACK,
    # convolution, pooling, normalization; BLAS from Apple's Accelerate on
    # macOS, OpenBLAS elsewhere).
    #
    # This is the reference implementation of the backend interface: every
    # backend implements the same methods, with the same semantics, and the
    # cross-backend tests compare the others against this one.
    #
    # Native arrays are Maurograd::CPU::Array, of dtype :f32 (float32, the
    # default), :f64 or :i32. Host data (Ruby numbers and Arrays) becomes
    # :f32; Numo arrays, when the program has loaded Numo, keep their
    # dtype.
    module CPU
      # The extension's functions.
      Lib = ::Maurograd::CPU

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
        x.is_a?(Lib::Array)
      end

      # Converts host data into a native array (see Maurograd::CPU.host):
      # Ruby numbers and Arrays become :f32, CPU arrays are kept as they
      # are, Numo arrays and other backends' arrays are copied.
      #
      # @param x [Numeric, Array, Maurograd::CPU::Array, Numo::NArray, native array of another backend]
      # @return [Maurograd::CPU::Array]
      def from(x)
        native?(x) ? x : Lib.host(x)
      end

      # Forces the computation of the given arrays. A no-op here: the CPU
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

      # A native array's values in host memory, as a CPU array (here, the
      # array itself).
      #
      # @param x [native array]
      # @return [Maurograd::CPU::Array]
      def to_host(x)
        x
      end

      # A Numo copy of a native array. Needs Numo, which Maurograd doesn't
      # depend on: `require "numo/narray"` first.
      #
      # @param x [native array]
      # @return [Numo::NArray]
      # @raise [LoadError] if Numo isn't loaded
      def to_numo(x)
        x.to_numo
      end

      # The single value of a one-element array, as a Ruby Float.
      #
      # @param x [native array]
      # @return [Float]
      # @raise [ArgumentError] if x has more than one element
      def item(x)
        raise ArgumentError, "item needs a one-element array, got shape #{x.shape.inspect}" unless x.size == 1

        x.item.to_f
      end

      # --- Creation and randomness --------------------------------------------

      # A float32 array of zeros.
      #
      # @param shape [Array<Integer>]
      # @return [native array]
      def zeros(shape)
        Lib.zeros(shape, :f32)
      end

      # A float32 array of ones.
      #
      # @param shape [Array<Integer>]
      # @return [native array]
      def ones(shape)
        Lib.full(shape, 1.0, :f32)
      end

      # Float 0/1 array where each element is 1 with probability keep_prob.
      #
      # @param shape [Array<Integer>]
      # @param keep_prob [Float] in [0, 1]
      # @return [native array]
      def bernoulli(shape, keep_prob)
        generator.bernoulli(shape, keep_prob, :f32)
      end

      # Seeds this backend's random number generator (#generator).
      #
      # @param n [Integer]
      # @return [void]
      def seed(n)
        generator.seed(n)
      end

      # Samples of the standard normal distribution N(0, 1).
      #
      # @param shape [Array<Integer>]
      # @return [native array] float32
      def normal(shape)
        generator.normal(shape, :f32)
      end

      # Samples of the uniform distribution on [0, 1).
      #
      # @param shape [Array<Integer>]
      # @return [native array] float32
      def uniform(shape)
        generator.uniform(shape, :f32)
      end

      # The backend's random number generator, which Maurograd.seed!
      # seeds.
      #
      # @return [Maurograd::CPU::Generator]
      def generator
        Lib.generator
      end

      # --- Shape --------------------------------------------------------------

      # x's elements in a new shape, in row-major order.
      #
      # @param x [native array]
      # @param shape [Array<Integer>] concrete dimensions (no -1)
      # @return [native array]
      def reshape(x, *shape)
        Lib.reshape(x, shape)
      end

      # Permutes axes (all of them must be given, like NumPy's transpose).
      #
      # @param x [native array]
      # @param axes [Array<Integer>] a permutation of 0...x.ndim
      # @return [native array]
      def transpose(x, *axes)
        Lib.transpose(x, axes)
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
        Lib.slice(x, axis, start, stop)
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
        Lib.pad(x, axis, before, after)
      end

      # Joins arrays of the same shape except along `axis`.
      #
      # @param arrays [Array<native array>]
      # @param axis [Integer] non-negative
      # @return [native array]
      def concat(arrays, axis)
        Lib.concat(arrays, axis)
      end

      # --- Reductions ---------------------------------------------------------
      #
      # axis: nil reduces over everything and returns a 0-dim array. Integer
      # arrays are reduced as float32.

      # The sum over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def sum(x, axis: nil, keepdims: false)
        Lib.reduce_sum(float(x), axis.nil? ? nil : Array(axis), keepdims)
      end

      # The mean over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def mean(x, axis: nil, keepdims: false)
        axes = axis.nil? ? (0...x.ndim).to_a : Array(axis)
        count = axes.reduce(1) { |n, a| n * x.shape[a] }
        sum(x, axis: axes, keepdims: keepdims) / count
      end

      # The maximum over all elements, or over the given axes.
      #
      # @param x [native array]
      # @param axis [Integer, Array<Integer>, nil] non-negative axes; all if nil
      # @param keepdims [Boolean]
      # @return [native array]
      def max(x, axis: nil, keepdims: false)
        Lib.reduce_max(float(x), axis.nil? ? nil : Array(axis), keepdims)
      end

      # --- Elementwise math ---------------------------------------------------

      # e^x, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def exp(x)
        Lib.exp(x)
      end

      # The natural logarithm, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def log(x)
        Lib.log(x)
      end

      # The square root, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def sqrt(x)
        Lib.sqrt(x)
      end

      # log(1 + x), accurate for x near 0 (where log(1 + x) would round 1 + x).
      #
      # @param x [native array]
      # @return [native array]
      def log1p(x)
        Lib.log1p(x)
      end

      # sin(x), x in radians, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def sin(x)
        Lib.sin(x)
      end

      # cos(x), x in radians, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def cos(x)
        Lib.cos(x)
      end

      # |x|, elementwise.
      #
      # @param x [native array]
      # @return [native array]
      def abs(x)
        Lib.abs(x)
      end

      # Elementwise maximum of two arrays, or of an array and a number.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def maximum(a, b)
        Lib.maximum(a, b)
      end

      # Elementwise minimum of two arrays, or of an array and a number.
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def minimum(a, b)
        Lib.minimum(a, b)
      end

      # 1.0 where a > b, 0.0 elsewhere: a mask for gradients, in a's float
      # dtype (float32 for integer arrays).
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def greater(a, b)
        float(Lib.greater(a, b))
      end

      # 1.0 where a >= b, 0.0 elsewhere: a mask for gradients, in a's
      # float dtype (float32 for integer arrays).
      #
      # @param a [native array]
      # @param b [native array, Numeric]
      # @return [native array]
      def greater_equal(a, b)
        float(Lib.greater_equal(a, b))
      end

      # True iff no element is NaN or infinite (used by Maurograd.debug
      # checks).
      #
      # @param x [native array]
      # @return [Boolean]
      def all_finite?(x)
        Lib.all_finite?(x)
      end

      # --- Linear algebra -----------------------------------------------------

      # 2D matrix product [M, K] x [K, N] -> [M, N].
      #
      # @param a [native array] [M, K]
      # @param b [native array] [K, N]
      # @return [native array] [M, N]
      def matmul(a, b)
        Lib.matmul(a, b, false, false)
      end

      # x with a x = b, for a square [n, n] and b [n] or [n, k].
      #
      # @param a [native array] [n, n]
      # @param b [native array] [n] or [n, k]
      # @return [native array] x, of b's shape
      # @raise [ArgumentError] for a singular a
      def solve(a, b)
        Lib.solve(a, b)
      end

      # The inverse of a square matrix.
      #
      # @param a [native array] [n, n]
      # @return [native array] [n, n]
      # @raise [ArgumentError] for a singular a
      def inv(a)
        Lib.inv(a)
      end

      # log |det a|, as a scalar array: -Infinity for a singular matrix.
      #
      # @param a [native array] [n, n]
      # @return [native array] a scalar
      def logdet(a)
        Lib.logdet(a)
      end

      # --- Encoding -----------------------------------------------------------

      # Float [N, C] one-hot encoding of integer class indices [N].
      #
      # @param indices [native array, Array<Integer>] [N], in 0...num_classes
      # @param num_classes [Integer] C
      # @return [native array] [N, C]
      # @raise [ArgumentError] for an index out of range
      def one_hot(indices, num_classes)
        indices = native?(indices) ? Lib.cast(indices, :i32) : Lib.array(indices, :i32)
        Lib.one_hot(indices, num_classes, :f32)
      end

      # x as a float array: integer arrays become float32.
      #
      # @param x [native array]
      # @return [native array]
      # @private
      def float(x)
        (x.dtype == :i32) ? Lib.cast(x, :f32) : x
      end
    end

    register(:cpu, CPU)
  end
end
