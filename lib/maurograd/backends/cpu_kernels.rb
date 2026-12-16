module Maurograd
  module Backends
    module CPU
      # The CPU backend's IR kernels: one method per IR op, named after it,
      # taking the operands' Numo arrays and then the op's attributes,
      # positionally, in declaration order (see IR::Interpreter). Kernels
      # keep their operands' dtype: f32 is Numo::SFloat, f64 Numo::DFloat,
      # i32 Numo::Int32.
      module Kernels
        # The Numo class of each IR dtype.
        NUMO_CLASSES = {f32: ::Numo::SFloat, f64: ::Numo::DFloat, i32: ::Numo::Int32}.freeze

        module_function

        # --- Unary --------------------------------------------------------------

        # @param x [Numo::NArray]
        # @return [Numo::NArray] -x
        def neg(x) = -x

        # @param x [Numo::NArray]
        # @return [Numo::NArray] |x|
        def abs(x) = x.abs

        # @param x [Numo::NArray]
        # @return [Numo::NArray] e^x
        def exp(x) = ::Numo::NMath.exp(x)

        # @param x [Numo::NArray]
        # @return [Numo::NArray] the natural logarithm
        def log(x) = ::Numo::NMath.log(x)

        # @param x [Numo::NArray]
        # @return [Numo::NArray] log(1 + x)
        def log1p(x) = ::Numo::NMath.log1p(x)

        # @param x [Numo::NArray]
        # @return [Numo::NArray] the square root
        def sqrt(x) = ::Numo::NMath.sqrt(x)

        # @param x [Numo::NArray]
        # @return [Numo::NArray] the hyperbolic tangent
        def tanh(x) = ::Numo::NMath.tanh(x)

        # 1 / (1 + e^-x); for large negative x, e^-x overflows to infinity
        # and the result is 0, the right limit.
        #
        # @param x [Numo::NArray]
        # @return [Numo::NArray]
        def logistic(x) = 1.0 / (::Numo::NMath.exp(-x) + 1.0)

        # @param x [Numo::NArray]
        # @param exponent [Numeric]
        # @return [Numo::NArray] x ** exponent
        def pow(x, exponent) = x**exponent

        # --- Binary (broadcasting) ----------------------------------------------

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] a + b
        def add(a, b) = a + b

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] a - b
        def sub(a, b) = a - b

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] a * b
        def mul(a, b) = a * b

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] a / b
        def div(a, b) = a / b

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] the elementwise maximum
        def maximum(a, b) = a.class.maximum(a, b)

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] the elementwise minimum
        def minimum(a, b) = a.class.minimum(a, b)

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] 1 where a > b, 0 elsewhere, in a's dtype
        def greater(a, b) = a.class.cast(a.gt(b))

        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] 1 where a >= b, 0 elsewhere, in a's dtype
        def greater_equal(a, b) = a.class.cast(a.ge(b))

        # --- Reductions ---------------------------------------------------------

        # @param x [Numo::NArray]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Numo::NArray] the sum over the axes, in x's dtype
        def reduce_sum(x, axes, keepdims) = reduce(:sum, x, axes, keepdims)

        # @param x [Numo::NArray]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Numo::NArray] the maximum over the axes
        def reduce_max(x, axes, keepdims) = reduce(:max, x, axes, keepdims)

        # Numo's reductions return a Ruby number when they reduce every
        # axis, take `axis: []` as "every axis", and sum integers into
        # 64 bits: this gives back an array of x's class in every case.
        #
        # @private
        def self.reduce(method, x, axes, keepdims)
          return x if axes.empty?

          x.class.cast(x.public_send(method, axis: axes, keepdims: keepdims))
        end
        private_class_method :reduce
      end

      module_function

      # @return [Module] the IR kernels (Kernels)
      def ir_kernels = Kernels

      # The IR dtype of a native array.
      #
      # @param x [Numo::NArray]
      # @return [Symbol, nil] :f32, :f64 or :i32; nil for other Numo classes
      def ir_dtype(x) = Kernels::NUMO_CLASSES.key(x.class)
    end
  end
end
