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

      # --- Losses support -----------------------------------------------------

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

      # --- Fused NN kernels ---------------------------------------------------
      #
      # Each *_forward returns the result plus a backend-specific `ctx` with
      # whatever its *_backward needs; Ops treat ctx as opaque. All image
      # tensors are NCHW.

      # x [N,C,H,W], w [Cout,C,KH,KW], b [Cout] or nil -> [y [N,Cout,OH,OW], ctx]
      #
      # @param x [native array] [N, C, H, W]
      # @param w [native array] [Cout, C, KH, KW]
      # @param b [native array, nil] [Cout]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [Array] [y [N, Cout, OH, OW], ctx]
      def conv2d_forward(x, w, b, stride, padding)
        x = contiguous_sfloat(x)
        w = contiguous_sfloat(w)
        b &&= contiguous_sfloat(b)
        workspace = {}
        y = Maurograd::Ext.conv2d_forward(x, w, b, stride, padding, workspace)
        [y, {x: x, w: w, stride: stride, padding: padding, workspace: workspace}]
      end

      # -> [dx, dw, db] (nil for each gradient not requested)
      #
      # The want_* flags must be real booleans: the C side tests them with
      # Ruby truthiness (RTEST), where 0 counts as true.
      #
      # @param ctx [Object] from conv2d_forward
      # @param dout [native array] dL/dy, [N, Cout, OH, OW]
      # @param want_dx [Boolean]
      # @param want_dw [Boolean]
      # @param want_db [Boolean]
      # @return [Array<native array, nil>] [dx, dw, db]
      def conv2d_backward(ctx, dout, want_dx:, want_dw:, want_db:)
        Maurograd::Ext.conv2d_backward(
          ctx[:x], ctx[:w], contiguous_sfloat(dout),
          ctx[:stride], ctx[:padding],
          want_dx ? true : false, want_dw ? true : false, want_db ? true : false,
          ctx[:workspace]
        )
      end

      # Transposed convolution, w [Cin, Cout, Kh, Kw] (PyTorch's layout): the
      # gradient of a convolution with respect to its input, computed by the
      # C extension's col2im path. -> [y [N, Cout, OH, OW], ctx], with
      # OH = (H - 1) stride - 2 padding + Kh + output_padding.
      #
      # @param x [native array] [N, Cin, H, W]
      # @param w [native array] [Cin, Cout, Kh, Kw]
      # @param b [native array, nil] [Cout]
      # @param stride [Integer]
      # @param padding [Integer]
      # @param output_padding [Integer]
      # @return [Array] [y [N, Cout, OH, OW], ctx]
      def conv_transpose2d_forward(x, w, b, stride, padding, output_padding)
        x = contiguous_sfloat(x)
        w = contiguous_sfloat(w)
        oh, ow = Ops::ConvTranspose2D.output_size(x.shape, w.shape, stride, padding, output_padding)
        y = Maurograd::Ext.conv_transpose2d_forward(x, w, stride, padding, oh, ow)
        y += b.reshape(1, b.size, 1, 1) if b
        [y, {x: x, w: w, stride: stride, padding: padding}]
      end

      # -> [dx, dw, db]. A transposed convolution's input gradient is the
      # convolution of dout with the same weight; its weight gradient is a
      # convolution's weight gradient with input and output swapped (dout
      # as the input, x as the output's gradient). When both are wanted,
      # the im2col of dout computed for dx is reused for dw.
      #
      # @param ctx [Object] from conv_transpose2d_forward
      # @param dout [native array] dL/dy, [N, Cout, OH, OW]
      # @param want_dx [Boolean]
      # @param want_dw [Boolean]
      # @param want_db [Boolean]
      # @return [Array<native array, nil>] [dx, dw, db]
      def conv_transpose2d_backward(ctx, dout, want_dx:, want_dw:, want_db:)
        dout = contiguous_sfloat(dout)
        workspace = {}
        stride = ctx[:stride]
        padding = ctx[:padding]
        dx = (Maurograd::Ext.conv2d_forward(dout, ctx[:w], nil, stride, padding, workspace) if want_dx)
        dw = if want_dw
          Maurograd::Ext.conv2d_backward(dout, ctx[:w], ctx[:x], stride, padding, false, true, false, workspace)[1]
        end
        db = (dout.sum(axis: [0, 2, 3]) if want_db)
        [dx, dw, db]
      end

      # Padding cells count as 0; ties go to the first maximum.
      # -> [y [N,C,OH,OW], ctx]
      #
      # @param x [native array] [N, C, H, W]
      # @param kh [Integer]
      # @param kw [Integer]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [Array] [y [N, C, OH, OW], ctx]
      def maxpool2d_forward(x, kh, kw, stride, padding)
        x = contiguous_sfloat(x)
        y, argmax = Maurograd::Ext.maxpool2d_forward(x, kh, kw, stride, padding)
        [y, {argmax: argmax, input_shape: x.shape}]
      end

      # dL/dx of max pooling: each output's gradient goes to the input that won its window.
      #
      # @param ctx [Object] from maxpool2d_forward
      # @param dout [native array] dL/dy, [N, C, OH, OW]
      # @return [native array] dx, [N, C, H, W]
      def maxpool2d_backward(ctx, dout)
        Maurograd::Ext.maxpool2d_backward(contiguous_sfloat(dout), ctx[:argmax], ctx[:input_shape])
      end

      # max(0, x), elementwise.
      #
      # @param x [native array]
      # @return [Array] [y, ctx]
      def relu_forward(x)
        y = Maurograd::Ext.relu_forward(contiguous_sfloat(x))
        [y, y]
      end

      # dL/dx of ReLU: dout where the input was positive, 0 elsewhere.
      #
      # @param ctx [Object] from relu_forward
      # @param dout [native array] dL/dy
      # @return [native array] dx
      def relu_backward(ctx, dout)
        Maurograd::Ext.relu_backward(contiguous_sfloat(dout), ctx)
      end

      # Per-channel batch normalization. With mean/var nil (training) uses
      # the batch statistics, otherwise the given running ones.
      # -> [y, ctx, batch_mean [C], batch_var [C] (biased)]
      #
      # @param x [native array] [N, C, H, W]
      # @param mean [native array, nil] running mean, [C], or nil for batch statistics
      # @param var [native array, nil] running variance, [C], or nil
      # @param gamma [native array, nil] [C]
      # @param beta [native array, nil] [C]
      # @param eps [Float]
      # @return [Array] [y, ctx, batch_mean, batch_var]
      def batchnorm2d_forward(x, mean, var, gamma, beta, eps)
        x = contiguous_sfloat(x)
        mean &&= contiguous_sfloat(mean)
        var &&= contiguous_sfloat(var)
        gamma &&= contiguous_sfloat(gamma)
        beta &&= contiguous_sfloat(beta)
        y, x_hat, bmean, bvar, inv_std = Maurograd::Ext.batchnorm2d_forward(x, mean, var, gamma, beta, eps)
        [y, {x_hat: x_hat, inv_std: inv_std, gamma: gamma}, bmean, bvar]
      end

      # training: whether forward used batch statistics. -> [dx, dgamma, dbeta]
      #
      # @param ctx [Object] from batchnorm2d_forward
      # @param dout [native array] dL/dy, [N, C, H, W]
      # @param training [Boolean]
      # @return [Array<native array, nil>] [dx, dgamma, dbeta]
      def batchnorm2d_backward(ctx, dout, training:)
        Maurograd::Ext.batchnorm2d_backward(
          contiguous_sfloat(dout), ctx[:x_hat], ctx[:inv_std], ctx[:gamma], training
        )
      end

      # Group normalization; see Ops::GroupNorm.
      #
      # @param x [native array] [N, C, ...]
      # @param gamma [native array, nil] [C]
      # @param beta [native array, nil] [C]
      # @param groups [Integer]
      # @param eps [Float]
      # @return [Array] [y, ctx]
      def group_norm_forward(x, gamma, beta, groups, eps)
        gamma &&= contiguous_sfloat(gamma)
        y, x_hat, inv_std = Maurograd::Ext.group_norm_forward(
          contiguous_sfloat(x), gamma, beta && contiguous_sfloat(beta), groups, eps
        )
        [y, {x_hat: x_hat, inv_std: inv_std, gamma: gamma, groups: groups}]
      end

      # Group normalization's gradients.
      #
      # @param ctx [Object] from group_norm_forward
      # @param dout [native array] dL/dy
      # @return [Array<native array, nil>] [dx, dgamma, dbeta]
      def group_norm_backward(ctx, dout)
        Maurograd::Ext.group_norm_backward(contiguous_sfloat(dout), ctx[:x_hat], ctx[:inv_std], ctx[:gamma], ctx[:groups])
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
