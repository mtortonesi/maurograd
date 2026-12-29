module Maurograd
  module Backends
    module CPU
      # The CPU backend's IR kernels: one method per IR op, named after it,
      # taking the operands' arrays (Maurograd::CPU::Array) and then the
      # op's attributes, positionally, in declaration order (see
      # IR::Interpreter). Each calls a C kernel of the maurograd_cpu
      # extension, which keeps its operands' dtype (:f32, :f64 or :i32) and
      # raises ArgumentError for operands of different dtypes.
      module Kernels
        # The extension's functions.
        Lib = ::Maurograd::CPU

        module_function

        # --- Unary --------------------------------------------------------------

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] -x
        def neg(x) = Lib.neg(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] |x|
        def abs(x) = Lib.abs(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] e^x
        def exp(x) = Lib.exp(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the natural logarithm
        def log(x) = Lib.log(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] log(1 + x)
        def log1p(x) = Lib.log1p(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the sine, x in radians
        def sin(x) = Lib.sin(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the cosine, x in radians
        def cos(x) = Lib.cos(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the square root
        def sqrt(x) = Lib.sqrt(x)

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the hyperbolic tangent
        def tanh(x) = Lib.tanh(x)

        # 1 / (1 + e^-x); for large negative x, e^-x overflows to infinity
        # and the result is 0, the right limit.
        #
        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array]
        def logistic(x) = Lib.logistic(x)

        # @param x [Maurograd::CPU::Array]
        # @param exponent [Numeric]
        # @return [Maurograd::CPU::Array] x ** exponent
        def pow(x, exponent) = Lib.pow(x, exponent)

        # --- Binary (broadcasting) ----------------------------------------------

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] a + b
        def add(a, b) = Lib.add(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] a - b
        def sub(a, b) = Lib.sub(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] a * b
        def mul(a, b) = Lib.mul(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] a / b
        def div(a, b) = Lib.div(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the elementwise maximum (NaN if either is)
        def maximum(a, b) = Lib.maximum(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] the elementwise minimum (NaN if either is)
        def minimum(a, b) = Lib.minimum(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] 1 where a > b, 0 elsewhere, in a's dtype
        def greater(a, b) = Lib.greater(a, b)

        # @param a [Maurograd::CPU::Array]
        # @param b [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] 1 where a >= b, 0 elsewhere, in a's dtype
        def greater_equal(a, b) = Lib.greater_equal(a, b)

        # --- Reductions ---------------------------------------------------------

        # Sums f32 in double.
        #
        # @param x [Maurograd::CPU::Array]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Maurograd::CPU::Array] the sum over the axes, in x's dtype
        def reduce_sum(x, axes, keepdims) = Lib.reduce_sum(x, axes, keepdims)

        # @param x [Maurograd::CPU::Array]
        # @param axes [Array<Integer>] non-negative, sorted
        # @param keepdims [Boolean]
        # @return [Maurograd::CPU::Array] the maximum over the axes
        def reduce_max(x, axes, keepdims) = Lib.reduce_max(x, axes, keepdims)

        # --- Shape (views where the data allows) ---------------------------------

        # @param x [Maurograd::CPU::Array]
        # @param shape [Array<Integer>]
        # @return [Maurograd::CPU::Array]
        def reshape(x, shape) = Lib.reshape(x, shape)

        # @param x [Maurograd::CPU::Array]
        # @param perm [Array<Integer>]
        # @return [Maurograd::CPU::Array]
        def transpose(x, perm) = Lib.transpose(x, perm)

        # @param x [Maurograd::CPU::Array]
        # @param shape [Array<Integer>]
        # @return [Maurograd::CPU::Array]
        def broadcast_to(x, shape) = Lib.broadcast_to(x, shape)

        # @param x [Maurograd::CPU::Array]
        # @param axis [Integer]
        # @param start [Integer]
        # @param stop [Integer]
        # @return [Maurograd::CPU::Array]
        def slice(x, axis, start, stop) = Lib.slice(x, axis, start, stop)

        # @param x [Maurograd::CPU::Array]
        # @param axis [Integer]
        # @param before [Integer]
        # @param after [Integer]
        # @return [Maurograd::CPU::Array]
        def pad(x, axis, before, after) = Lib.pad(x, axis, before, after)

        # @param xs [Array<Maurograd::CPU::Array>]
        # @param axis [Integer]
        # @return [Maurograd::CPU::Array]
        def concat(xs, axis) = Lib.concat(xs, axis)

        # --- Linear algebra -----------------------------------------------------

        # op(a) op(b), op transposing or not: BLAS's gemm takes transposed
        # views as transpose flags.
        #
        # @param a [Maurograd::CPU::Array] [m, k] ([k, m] with transpose_a)
        # @param b [Maurograd::CPU::Array] [k, n] ([n, k] with transpose_b)
        # @param transpose_a [Boolean]
        # @param transpose_b [Boolean]
        # @return [Maurograd::CPU::Array] [m, n]
        def matmul(a, b, transpose_a, transpose_b) = Lib.matmul(a, b, transpose_a, transpose_b)

        # @param a [Maurograd::CPU::Array] [n, n]
        # @param b [Maurograd::CPU::Array] [n] or [n, k]
        # @return [Maurograd::CPU::Array] x with a x = b
        # @raise [ArgumentError] for a singular a
        def solve(a, b) = Lib.solve(a, b)

        # @param a [Maurograd::CPU::Array] [n, n]
        # @return [Maurograd::CPU::Array]
        # @raise [ArgumentError] for a singular a
        def inv(a) = Lib.inv(a)

        # @param a [Maurograd::CPU::Array] [n, n]
        # @return [Maurograd::CPU::Array] log |det a|, a scalar (-Infinity if singular)
        def logdet(a) = Lib.logdet(a)

        # --- Convolution and pooling ----------------------------------------------

        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param w [Maurograd::CPU::Array] [Cout, C, KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Maurograd::CPU::Array] [N, Cout, OH, OW]
        def conv2d(x, w, stride, padding) = Lib.conv2d(x, w, stride, padding)

        # conv2d, keeping the copy of x its matrix product used (its
        # "planes") for the weight gradient (see .conv2d_weight_grad_using),
        # unless it's over 32 MB: making it again is then faster.
        #
        # @return [Array(Maurograd::CPU::Array, Hash)] [y, side data]
        def conv2d_saving(x, w, stride, padding)
          y, planes = Lib.conv2d_saving(x, w, stride, padding)
          [y, {x: x, kernel: w.shape[2..], stride: stride, padding: padding, planes: planes}]
        end

        # @param x [Maurograd::CPU::Array] [N, Cin, H, W]
        # @param w [Maurograd::CPU::Array] [Cin, Cout, KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @param output_padding [Array<Integer>] [along H, along W]
        # @return [Maurograd::CPU::Array] [N, Cout, OH, OW]
        def conv_transpose2d(x, w, stride, padding, output_padding) = Lib.conv_transpose2d(x, w, stride, padding, output_padding)

        # Copies x into planes again (see .conv2d_weight_grad_using).
        #
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param g [Maurograd::CPU::Array] [N, Cout, OH, OW]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Maurograd::CPU::Array] [Cout, C, KH, KW]
        def conv2d_weight_grad(x, g, kernel, stride, padding) = Lib.conv2d_weight_grad(x, g, kernel, stride, padding, nil)

        # conv2d_weight_grad with the planes conv2d_saving kept, when x is
        # that convolution's input (and the window the same); else nil.
        #
        # @return [Maurograd::CPU::Array, nil]
        def conv2d_weight_grad_using(saved, x, g, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          Lib.conv2d_weight_grad(x, g, kernel, stride, padding, saved[:planes])
        end

        # Padding cells count as 0.
        #
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Maurograd::CPU::Array] [N, C, OH, OW]
        def maxpool2d(x, kernel, stride, padding) = Lib.maxpool2d(x, kernel, stride, padding).first

        # maxpool2d, keeping the argmax of each window for
        # .maxpool2d_grad_using.
        #
        # @return [Array(Maurograd::CPU::Array, Hash)] [y, side data]
        def maxpool2d_saving(x, kernel, stride, padding)
          y, argmax = Lib.maxpool2d(x, kernel, stride, padding)
          [y, {x: x, kernel: kernel, stride: stride, padding: padding, argmax: argmax}]
        end

        # Recomputes the argmax of each window (see .maxpool2d_grad_using).
        #
        # @param g [Maurograd::CPU::Array] [N, C, OH, OW]
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Maurograd::CPU::Array] [N, C, H, W]
        def maxpool2d_grad(g, x, kernel, stride, padding)
          Lib.maxpool2d_grad(g, Lib.maxpool2d(x, kernel, stride, padding).last, x.shape)
        end

        # maxpool2d_grad with the argmax maxpool2d_saving kept, when x is that
        # pooling's input (and the window the same); else nil.
        #
        # @return [Maurograd::CPU::Array, nil]
        def maxpool2d_grad_using(saved, g, x, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          Lib.maxpool2d_grad(g, saved[:argmax], x.shape)
        end

        # --- Creation -----------------------------------------------------------

        # @param value [Numeric]
        # @param dtype [Symbol]
        # @return [Maurograd::CPU::Array] a scalar
        def constant(value, dtype) = Lib.full([], value, dtype)

        # @param indices [Maurograd::CPU::Array] i32
        # @param num_classes [Integer]
        # @param dtype [Symbol]
        # @return [Maurograd::CPU::Array] indices' shape + [num_classes]
        # @raise [ArgumentError] for an index out of range
        def one_hot(indices, num_classes, dtype) = Lib.one_hot(indices, num_classes, dtype)

        # @param x [Maurograd::CPU::Array]
        # @param dtype [Symbol]
        # @return [Maurograd::CPU::Array]
        def cast(x, dtype) = Lib.cast(x, dtype)

        # --- Random (the backend's Philox generator, CPU.generator) ---------------

        # @param shape [Array<Integer>]
        # @param dtype [Symbol] :f32 or :f64
        # @return [Maurograd::CPU::Array]
        def random_normal(shape, dtype) = CPU.generator.normal(shape, dtype)

        # @param shape [Array<Integer>]
        # @param dtype [Symbol] :f32 or :f64
        # @return [Maurograd::CPU::Array]
        def random_uniform(shape, dtype) = CPU.generator.uniform(shape, dtype)

        # @param shape [Array<Integer>]
        # @param p [Numeric] the probability of a 1
        # @param dtype [Symbol] :f32 or :f64
        # @return [Maurograd::CPU::Array]
        def random_bernoulli(shape, p, dtype) = CPU.generator.bernoulli(shape, p, dtype)

        # --- Extension ops ------------------------------------------------------

        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] max(x, 0) (0 for NaN)
        def relu(x) = Lib.relu(x)

        # @param g [Maurograd::CPU::Array]
        # @param x [Maurograd::CPU::Array]
        # @return [Maurograd::CPU::Array] g where x > 0, else 0
        def relu_grad(g, x) = Lib.relu_grad(g, x)

        # @param g [Maurograd::CPU::Array]
        # @param y [Maurograd::CPU::Array] tanh(x)
        # @return [Maurograd::CPU::Array] g (1 - y^2)
        def tanh_grad(g, y) = Lib.tanh_grad(g, y)

        # @param g [Maurograd::CPU::Array]
        # @param y [Maurograd::CPU::Array] logistic(x)
        # @return [Maurograd::CPU::Array] g y (1 - y)
        def logistic_grad(g, y) = Lib.logistic_grad(g, y)

        # Batch statistics, biased variance.
        #
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param gamma [Maurograd::CPU::Array] [C]
        # @param beta [Maurograd::CPU::Array] [C]
        # @param eps [Numeric]
        # @return [Maurograd::CPU::Array] [N, C, H, W]
        def batchnorm2d(x, gamma, beta, eps) = Lib.batchnorm2d(x, gamma, beta, eps).first

        # batchnorm2d, keeping the standardized input and the inverse
        # standard deviations for .batchnorm2d_grad_using, and the channels'
        # means and variances for .batchnorm2d_statistics_using.
        #
        # @return [Array(Maurograd::CPU::Array, Hash)] [y, side data]
        def batchnorm2d_saving(x, gamma, beta, eps)
          y, x_hat, inv_std, mean, var = Lib.batchnorm2d(x, gamma, beta, eps)
          [y, {x: x, gamma: gamma, eps: eps, x_hat: x_hat, inv_std: inv_std, mean: mean, var: var}]
        end

        # Recomputes the statistics from x (see .batchnorm2d_grad_using).
        #
        # @param g [Maurograd::CPU::Array] [N, C, H, W]
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @param gamma [Maurograd::CPU::Array] [C]
        # @param eps [Numeric]
        # @return [Array<Maurograd::CPU::Array>] [dx, dgamma, dbeta]
        def batchnorm2d_grad(g, x, gamma, eps)
          _, x_hat, inv_std = Lib.batchnorm2d(x, gamma, nil, eps)
          Lib.batchnorm2d_grad(g, x_hat, inv_std, gamma)
        end

        # batchnorm2d_grad with what batchnorm2d_saving kept, for the same x,
        # gamma and eps; else nil.
        #
        # @return [Array<Maurograd::CPU::Array>, nil]
        def batchnorm2d_grad_using(saved, g, x, gamma, eps)
          return nil unless saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:eps] == eps

          Lib.batchnorm2d_grad(g, saved[:x_hat], saved[:inv_std], gamma)
        end

        # The channels' means and unbiased variances.
        #
        # @param x [Maurograd::CPU::Array] [N, C, H, W]
        # @return [Array<Maurograd::CPU::Array>] [mean [C], variance [C]]
        def batchnorm2d_statistics(x) = Lib.batchnorm2d_statistics(x)

        # batchnorm2d_statistics from what batchnorm2d_saving kept, for the
        # same x; else nil.
        #
        # @return [Array<Maurograd::CPU::Array>, nil]
        def batchnorm2d_statistics_using(saved, x)
          return nil unless saved[:x].equal?(x)

          saved.values_at(:mean, :var)
        end

        # @param x [Maurograd::CPU::Array] [N, C, ...]
        # @param gamma [Maurograd::CPU::Array] [C]
        # @param beta [Maurograd::CPU::Array] [C]
        # @param groups [Integer]
        # @param eps [Numeric]
        # @return [Maurograd::CPU::Array]
        def group_norm(x, gamma, beta, groups, eps) = Lib.group_norm(x, gamma, beta, groups, eps).first

        # group_norm, keeping the standardized input and the inverse
        # standard deviations for .group_norm_grad_using.
        #
        # @return [Array(Maurograd::CPU::Array, Hash)] [y, side data]
        def group_norm_saving(x, gamma, beta, groups, eps)
          y, x_hat, inv_std = Lib.group_norm(x, gamma, beta, groups, eps)
          [y, {x: x, gamma: gamma, groups: groups, eps: eps, x_hat: x_hat, inv_std: inv_std}]
        end

        # Recomputes the statistics from x (see .group_norm_grad_using).
        #
        # @param g [Maurograd::CPU::Array] [N, C, ...]
        # @param x [Maurograd::CPU::Array] [N, C, ...]
        # @param gamma [Maurograd::CPU::Array] [C]
        # @param groups [Integer]
        # @param eps [Numeric]
        # @return [Array<Maurograd::CPU::Array>] [dx, dgamma, dbeta]
        def group_norm_grad(g, x, gamma, groups, eps)
          _, x_hat, inv_std = Lib.group_norm(x, gamma, nil, groups, eps)
          Lib.group_norm_grad(g, x_hat, inv_std, gamma, groups)
        end

        # group_norm_grad with what group_norm_saving kept, for the same x,
        # gamma, groups and eps; else nil.
        #
        # @return [Array<Maurograd::CPU::Array>, nil]
        def group_norm_grad_using(saved, g, x, gamma, groups, eps)
          same = saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:groups] == groups && saved[:eps] == eps
          return nil unless same

          Lib.group_norm_grad(g, saved[:x_hat], saved[:inv_std], gamma, groups)
        end
      end

      module_function

      # @return [Module] the IR kernels (Kernels)
      def ir_kernels = Kernels

      # The IR dtype of a native array.
      #
      # @param x [Maurograd::CPU::Array]
      # @return [Symbol] :f32, :f64 or :i32
      def ir_dtype(x) = x.dtype
    end
  end
end
