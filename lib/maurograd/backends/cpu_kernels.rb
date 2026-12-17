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

        # f32 in C (vectorized with Accelerate), other dtypes with Numo.
        #
        # @param x [Numo::NArray]
        # @return [Numo::NArray] the hyperbolic tangent
        def tanh(x) = x.is_a?(::Numo::SFloat) ? Maurograd::Ext.tanh(CPU.contiguous_sfloat(x)) : ::Numo::NMath.tanh(x)

        # 1 / (1 + e^-x); for large negative x, e^-x overflows to infinity
        # and the result is 0, the right limit. f32 in C (vectorized with
        # Accelerate), other dtypes with Numo.
        #
        # @param x [Numo::NArray]
        # @return [Numo::NArray]
        def logistic(x)
          return Maurograd::Ext.logistic(CPU.contiguous_sfloat(x)) if x.is_a?(::Numo::SFloat)

          1.0 / (::Numo::NMath.exp(-x) + 1.0)
        end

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

        # f32 operands of the same shape, or with one a single element,
        # go to a C kernel (Numo's comparisons, a Bit array then cast, take
        # ~15x longer); others to Numo.
        #
        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] 1 where a > b, 0 elsewhere, in a's dtype
        def greater(a, b) = compare(a, b, false) || a.class.cast(a.gt(b))

        # Like greater, with a C kernel for the same operands.
        #
        # @param a [Numo::NArray]
        # @param b [Numo::NArray]
        # @return [Numo::NArray] 1 where a >= b, 0 elsewhere, in a's dtype
        def greater_equal(a, b) = compare(a, b, true) || a.class.cast(a.ge(b))

        # --- Reductions ---------------------------------------------------------

        # @param x [Numo::NArray]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Numo::NArray] the sum over the axes, in x's dtype
        def reduce_sum(x, axes, keepdims) = channel_sum(x, axes, keepdims) || reduce(:sum, x, axes, keepdims)

        # @param x [Numo::NArray]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Numo::NArray] the maximum over the axes
        def reduce_max(x, axes, keepdims) = reduce(:max, x, axes, keepdims)

        # --- Shape --------------------------------------------------------------

        # @param x [Numo::NArray]
        # @param shape [Array<Integer>]
        # @return [Numo::NArray]
        def reshape(x, shape) = shape.empty? ? x.class.cast(x.flatten[0]) : x.reshape(*shape)

        # @param x [Numo::NArray]
        # @param perm [Array<Integer>]
        # @return [Numo::NArray]
        def transpose(x, perm) = x.transpose(*perm)

        # @param x [Numo::NArray]
        # @param shape [Array<Integer>]
        # @return [Numo::NArray]
        def broadcast_to(x, shape) = x.class.new(*shape).store(x)

        # @param x [Numo::NArray]
        # @param axis [Integer]
        # @param start [Integer]
        # @param stop [Integer]
        # @return [Numo::NArray]
        def slice(x, axis, start, stop) = CPU.slice(x, axis, start, stop)

        # @param x [Numo::NArray]
        # @param axis [Integer]
        # @param before [Integer]
        # @param after [Integer]
        # @return [Numo::NArray]
        def pad(x, axis, before, after) = CPU.pad(x, axis, before, after)

        # @param xs [Array<Numo::NArray>]
        # @param axis [Integer]
        # @return [Numo::NArray]
        def concat(xs, axis) = CPU.concat(xs, axis)

        # --- Linear algebra -----------------------------------------------------

        # op(a) op(b), op transposing or not: BLAS's gemm takes the
        # transposed (strided) views as they are.
        #
        # @param a [Numo::NArray] [m, k] ([k, m] with transpose_a)
        # @param b [Numo::NArray] [k, n] ([n, k] with transpose_b)
        # @param transpose_a [Boolean]
        # @param transpose_b [Boolean]
        # @return [Numo::NArray] [m, n]
        def matmul(a, b, transpose_a, transpose_b)
          (transpose_a ? a.transpose(1, 0) : a).dot(transpose_b ? b.transpose(1, 0) : b)
        end

        # @param a [Numo::NArray] [n, n]
        # @param b [Numo::NArray] [n] or [n, k]
        # @return [Numo::NArray] x with a x = b
        def solve(a, b) = ::Numo::Linalg.solve(a, b)

        # @param a [Numo::NArray] [n, n]
        # @return [Numo::NArray]
        def inv(a) = ::Numo::Linalg.inv(a)

        # @param a [Numo::NArray] [n, n]
        # @return [Numo::NArray] log |det a|, a scalar
        def logdet(a) = a.class.cast(::Numo::Linalg.slogdet(a)[1])

        # --- Convolution and pooling (C kernels: f32 only) ---------------------

        # @param x [Numo::SFloat] [N, C, H, W]
        # @param w [Numo::SFloat] [Cout, C, KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Numo::SFloat] [N, Cout, OH, OW]
        def conv2d(x, w, stride, padding)
          f32!(:conv2d, x)
          Maurograd::Ext.conv2d_forward(CPU.contiguous_sfloat(x), CPU.contiguous_sfloat(w), nil, stride, padding, {})
        end

        # conv2d, keeping its im2col (the workspace) for the weight
        # gradient (see .conv2d_weight_grad_using). nil for other dtypes.
        #
        # @return [Array(Numo::SFloat, Hash), nil] [y, side data]
        def conv2d_saving(x, w, stride, padding)
          return nil unless x.is_a?(::Numo::SFloat)

          workspace = {}
          xc = CPU.contiguous_sfloat(x)
          y = Maurograd::Ext.conv2d_forward(xc, CPU.contiguous_sfloat(w), nil, stride, padding, workspace)
          [y, {x: x, contiguous_x: xc, kernel: w.shape[2..], stride: stride, padding: padding, workspace: workspace}]
        end

        # @param x [Numo::SFloat] [N, Cin, H, W]
        # @param w [Numo::SFloat] [Cin, Cout, KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @param output_padding [Array<Integer>] [along H, along W]
        # @return [Numo::SFloat] [N, Cout, OH, OW]
        def conv_transpose2d(x, w, stride, padding, output_padding)
          f32!(:conv_transpose2d, x)
          oh, ow = [0, 1].map { |i| ((x.shape[2 + i] - 1) * stride) - (2 * padding) + w.shape[2 + i] + output_padding[i] }
          Maurograd::Ext.conv_transpose2d_forward(CPU.contiguous_sfloat(x), CPU.contiguous_sfloat(w), stride, padding, oh, ow)
        end

        # Recomputes the im2col of x (see .conv2d_weight_grad_using).
        #
        # @param x [Numo::SFloat] [N, C, H, W]
        # @param g [Numo::SFloat] [N, Cout, OH, OW]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Numo::SFloat] [Cout, C, KH, KW]
        def conv2d_weight_grad(x, g, kernel, stride, padding)
          f32!(:conv2d_weight_grad, x)
          weight_grad(CPU.contiguous_sfloat(x), g, kernel, stride, padding, {})
        end

        # conv2d_weight_grad with the im2col conv2d_saving kept, when x is
        # that convolution's input (and the window the same); else nil.
        #
        # @return [Numo::SFloat, nil]
        def conv2d_weight_grad_using(saved, x, g, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          weight_grad(saved[:contiguous_x], g, kernel, stride, padding, saved[:workspace])
        end

        # @param x [Numo::SFloat] [N, C, H, W]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Numo::SFloat] [N, C, OH, OW]
        def maxpool2d(x, kernel, stride, padding)
          f32!(:maxpool2d, x)
          Maurograd::Ext.maxpool2d_forward(CPU.contiguous_sfloat(x), *kernel, stride, padding).first
        end

        # maxpool2d, keeping the argmax of each window for
        # .maxpool2d_grad_using. nil for other dtypes.
        #
        # @return [Array(Numo::SFloat, Hash), nil] [y, side data]
        def maxpool2d_saving(x, kernel, stride, padding)
          return nil unless x.is_a?(::Numo::SFloat)

          y, argmax = Maurograd::Ext.maxpool2d_forward(CPU.contiguous_sfloat(x), *kernel, stride, padding)
          [y, {x: x, kernel: kernel, stride: stride, padding: padding, argmax: argmax}]
        end

        # Recomputes the argmax of each window (see .maxpool2d_grad_using).
        #
        # @param g [Numo::SFloat] [N, C, OH, OW]
        # @param x [Numo::SFloat] [N, C, H, W]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Numo::SFloat] [N, C, H, W]
        def maxpool2d_grad(g, x, kernel, stride, padding)
          f32!(:maxpool2d_grad, x)
          argmax = Maurograd::Ext.maxpool2d_forward(CPU.contiguous_sfloat(x), *kernel, stride, padding).last
          Maurograd::Ext.maxpool2d_backward(CPU.contiguous_sfloat(g), argmax, x.shape)
        end

        # maxpool2d_grad with the argmax maxpool2d_saving kept, when x is that
        # pooling's input (and the window the same); else nil.
        #
        # @return [Numo::SFloat, nil]
        def maxpool2d_grad_using(saved, g, x, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          Maurograd::Ext.maxpool2d_backward(CPU.contiguous_sfloat(g), saved[:argmax], x.shape)
        end

        # --- Creation -----------------------------------------------------------

        # @param value [Numeric]
        # @param dtype [Symbol]
        # @return [Numo::NArray] a scalar
        def constant(value, dtype) = NUMO_CLASSES.fetch(dtype).cast(value)

        # @param indices [Numo::Int32]
        # @param num_classes [Integer]
        # @param dtype [Symbol]
        # @return [Numo::NArray] indices' shape + [num_classes]
        # @raise [ArgumentError] for an index out of range
        def one_hot(indices, num_classes, dtype)
          flat = CPU.one_hot(indices.flatten, num_classes)
          NUMO_CLASSES.fetch(dtype).cast(flat).reshape(*indices.shape, num_classes)
        end

        # @param x [Numo::NArray]
        # @param dtype [Symbol]
        # @return [Numo::NArray]
        def cast(x, dtype) = NUMO_CLASSES.fetch(dtype).cast(x)

        # --- Random (Numo's generator) -------------------------------------------

        # @param shape [Array<Integer>]
        # @param dtype [Symbol] :f32 or :f64
        # @return [Numo::NArray]
        def random_normal(shape, dtype) = NUMO_CLASSES.fetch(dtype).new(*shape).rand_norm

        # @param shape [Array<Integer>]
        # @param dtype [Symbol] :f32 or :f64
        # @return [Numo::NArray]
        def random_uniform(shape, dtype) = NUMO_CLASSES.fetch(dtype).new(*shape).rand

        # As CPU.bernoulli, so that the same seed gives the same masks.
        #
        # @param shape [Array<Integer>]
        # @param p [Numeric] the probability of a 1
        # @param dtype [Symbol] :f32 or :f64
        # @return [Numo::NArray]
        def random_bernoulli(shape, p, dtype)
          cls = NUMO_CLASSES.fetch(dtype)
          cls.cast(cls.new(*shape).rand >= (1.0 - p))
        end

        # --- Extension ops (C kernels: f32 only; other dtypes raise
        # NotImplementedError, and the interpreter runs the decomposition) --

        # @param x [Numo::SFloat]
        # @return [Numo::SFloat] max(x, 0)
        def relu(x)
          f32!(:relu, x)
          Maurograd::Ext.relu_forward(CPU.contiguous_sfloat(x))
        end

        # @param g [Numo::SFloat]
        # @param x [Numo::SFloat] of g's shape
        # @return [Numo::SFloat] g where x > 0, 0 elsewhere
        def relu_grad(g, x)
          f32!(:relu_grad, x)
          f32!(:relu_grad, g)
          Maurograd::Ext.relu_backward(CPU.contiguous_sfloat(g), CPU.contiguous_sfloat(x))
        end

        # @param g [Numo::NArray]
        # @param y [Numo::NArray] tanh's result, of g's type
        # @return [Numo::NArray] g * (1 - y^2)
        def tanh_grad(g, y)
          return Maurograd::Ext.tanh_grad(CPU.contiguous_sfloat(g), CPU.contiguous_sfloat(y)) if y.is_a?(::Numo::SFloat)

          g * (1.0 - (y * y))
        end

        # @param g [Numo::NArray]
        # @param y [Numo::NArray] the logistic function's result, of g's type
        # @return [Numo::NArray] g * y * (1 - y)
        def logistic_grad(g, y)
          return Maurograd::Ext.logistic_grad(CPU.contiguous_sfloat(g), CPU.contiguous_sfloat(y)) if y.is_a?(::Numo::SFloat)

          g * (y * (1.0 - y))
        end

        # @param x [Numo::SFloat] [N, C, H, W]
        # @param gamma [Numo::SFloat] [C]
        # @param beta [Numo::SFloat] [C]
        # @param eps [Numeric]
        # @return [Numo::SFloat] [N, C, H, W]
        def batchnorm2d(x, gamma, beta, eps)
          f32!(:batchnorm2d, x)
          batchnorm(x, gamma, beta, eps).first
        end

        # batchnorm2d, keeping the standardized input and the inverse
        # standard deviations for .batchnorm2d_grad_using. nil for other
        # dtypes.
        #
        # @return [Array(Numo::SFloat, Hash), nil] [y, side data]
        def batchnorm2d_saving(x, gamma, beta, eps)
          return nil unless x.is_a?(::Numo::SFloat)

          y, x_hat, inv_std = batchnorm(x, gamma, beta, eps)
          [y, {x: x, gamma: gamma, eps: eps, x_hat: x_hat, inv_std: inv_std}]
        end

        # Recomputes the statistics from x (see .batchnorm2d_grad_using).
        #
        # @param g [Numo::SFloat] [N, C, H, W]
        # @param x [Numo::SFloat] [N, C, H, W]
        # @param gamma [Numo::SFloat] [C]
        # @param eps [Numeric]
        # @return [Array<Numo::SFloat>] [dx, dgamma, dbeta]
        def batchnorm2d_grad(g, x, gamma, eps)
          f32!(:batchnorm2d_grad, x)
          _, x_hat, inv_std = batchnorm(x, gamma, nil, eps)
          Maurograd::Ext.batchnorm2d_backward(CPU.contiguous_sfloat(g), x_hat, inv_std, CPU.contiguous_sfloat(gamma), true)
        end

        # batchnorm2d_grad with what batchnorm2d_saving kept, for the same x,
        # gamma and eps; else nil.
        #
        # @return [Array<Numo::SFloat>, nil]
        def batchnorm2d_grad_using(saved, g, x, gamma, eps)
          return nil unless saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:eps] == eps

          Maurograd::Ext.batchnorm2d_backward(CPU.contiguous_sfloat(g), saved[:x_hat], saved[:inv_std], CPU.contiguous_sfloat(gamma), true)
        end

        # @param x [Numo::SFloat] [N, C, ...]
        # @param gamma [Numo::SFloat] [C]
        # @param beta [Numo::SFloat] [C]
        # @param groups [Integer]
        # @param eps [Numeric]
        # @return [Numo::SFloat]
        def group_norm(x, gamma, beta, groups, eps)
          f32!(:group_norm, x)
          group_normalize(x, gamma, beta, groups, eps).first
        end

        # group_norm, keeping the standardized input and the inverse
        # standard deviations for .group_norm_grad_using. nil for other
        # dtypes.
        #
        # @return [Array(Numo::SFloat, Hash), nil] [y, side data]
        def group_norm_saving(x, gamma, beta, groups, eps)
          return nil unless x.is_a?(::Numo::SFloat)

          y, x_hat, inv_std = group_normalize(x, gamma, beta, groups, eps)
          [y, {x: x, gamma: gamma, groups: groups, eps: eps, x_hat: x_hat, inv_std: inv_std}]
        end

        # Recomputes the statistics from x (see .group_norm_grad_using).
        #
        # @param g [Numo::SFloat] [N, C, ...]
        # @param x [Numo::SFloat] [N, C, ...]
        # @param gamma [Numo::SFloat] [C]
        # @param groups [Integer]
        # @param eps [Numeric]
        # @return [Array<Numo::SFloat>] [dx, dgamma, dbeta]
        def group_norm_grad(g, x, gamma, groups, eps)
          f32!(:group_norm_grad, x)
          _, x_hat, inv_std = group_normalize(x, gamma, nil, groups, eps)
          Maurograd::Ext.group_norm_backward(CPU.contiguous_sfloat(g), x_hat, inv_std, CPU.contiguous_sfloat(gamma), groups)
        end

        # group_norm_grad with what group_norm_saving kept, for the same x,
        # gamma, groups and eps; else nil.
        #
        # @return [Array<Numo::SFloat>, nil]
        def group_norm_grad_using(saved, g, x, gamma, groups, eps)
          same = saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:groups] == groups && saved[:eps] == eps
          return nil unless same

          Maurograd::Ext.group_norm_backward(CPU.contiguous_sfloat(g), saved[:x_hat], saved[:inv_std], CPU.contiguous_sfloat(gamma), groups)
        end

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

        # The weight gradient of a convolution of x (contiguous), through
        # the C kernel, which takes the weight only for its shape (zeros
        # stand in for it) and reuses an im2col in the workspace if any.
        #
        # @private
        def self.weight_grad(x, g, kernel, stride, padding, workspace)
          w = ::Numo::SFloat.zeros(g.shape[1], x.shape[1], *kernel)
          Maurograd::Ext.conv2d_backward(x, w, CPU.contiguous_sfloat(g), stride, padding, false, true, false, workspace)[1]
        end

        private_class_method :weight_grad

        # [y, x_hat, inv_std] of batch normalization with the batch's
        # statistics (beta may be nil: no shift).
        #
        # @private
        def self.batchnorm(x, gamma, beta, eps)
          y, x_hat, _mean, _var, inv_std = Maurograd::Ext.batchnorm2d_forward(
            CPU.contiguous_sfloat(x), nil, nil, CPU.contiguous_sfloat(gamma), beta && CPU.contiguous_sfloat(beta), eps
          )
          [y, x_hat, inv_std]
        end

        private_class_method :batchnorm

        # [y, x_hat, inv_std] of group normalization (beta may be nil).
        #
        # @private
        def self.group_normalize(x, gamma, beta, groups, eps)
          Maurograd::Ext.group_norm_forward(
            CPU.contiguous_sfloat(x), CPU.contiguous_sfloat(gamma), beta && CPU.contiguous_sfloat(beta), groups, eps
          )
        end

        private_class_method :group_normalize

        # The C sum over every axis but the channels (a bias's gradient), for
        # f32 [N, C, ...] arrays (else nil).
        #
        # @private
        def self.channel_sum(x, axes, keepdims)
          return nil unless x.is_a?(::Numo::SFloat) && x.ndim >= 3 && axes == [0, *2...x.ndim]

          sum = Maurograd::Ext.channel_sum(CPU.contiguous_sfloat(x))
          return sum unless keepdims

          shape = [1, x.shape[1], *[1] * (x.ndim - 2)]
          sum.empty? ? ::Numo::SFloat.zeros(*shape) : sum.reshape(*shape) # Numo can't reshape an empty array
        end

        private_class_method :channel_sum

        # The C comparison, for the operands it takes (else nil).
        #
        # @private
        def self.compare(a, b, or_equal)
          floats = a.is_a?(::Numo::SFloat) && b.is_a?(::Numo::SFloat)
          shapes = a.shape == b.shape || (b.size == 1 && b.ndim <= a.ndim) || (a.size == 1 && a.ndim <= b.ndim)
          return nil unless floats && shapes

          Maurograd::Ext.greater(CPU.contiguous_sfloat(a), CPU.contiguous_sfloat(b), or_equal)
        end

        private_class_method :compare

        # @raise [NotImplementedError] unless x is f32
        # @private
        def self.f32!(name, x)
          raise NotImplementedError, "the CPU kernel for #{name} supports f32 only, got #{x.class}" unless x.is_a?(::Numo::SFloat)
        end
        private_class_method :f32!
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
