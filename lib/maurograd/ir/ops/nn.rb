module Maurograd
  module IR
    # Convolution and pooling, on NCHW images. Stride and padding are the
    # same along H and W; padding adds zeros on every side.

    # Convolution of x [N, C, H, W] with w [Cout, C, KH, KW], no bias:
    # [N, Cout, OH, OW], OH = (H + 2 padding - KH) / stride + 1 (floored).
    define_op :conv2d do
      operands :x, :w
      attribute :stride, :integer, default: 1
      attribute :padding, :integer, default: 0
      dtypes :float
      infer do |x, w, stride:, padding:|
        dtype = Type.common_dtype(x, w)
        unless x.rank == 4 && w.rank == 4 && x.shape[1] == w.shape[1]
          raise ArgumentError, "expects x [N, C, H, W] and w [Cout, C, KH, KW], got #{x} and #{w}"
        end

        oh, ow = IR.window_output(x, w.shape[2..], stride, padding)
        Type.new(shape: [x.shape[0], w.shape[0], oh, ow], dtype: dtype)
      end
    end

    # Transposed convolution of x [N, Cin, H, W] with w [Cin, Cout, KH, KW]
    # (PyTorch's layout), the gradient of conv2d with respect to its input:
    # [N, Cout, OH, OW], OH = (H - 1) stride - 2 padding + KH + output_padding,
    # with 0 <= output_padding < stride.
    define_op :conv_transpose2d do
      operands :x, :w
      attribute :stride, :integer, default: 1
      attribute :padding, :integer, default: 0
      attribute :output_padding, :integer, default: 0
      dtypes :float
      infer do |x, w, stride:, padding:, output_padding:|
        dtype = Type.common_dtype(x, w)
        unless x.rank == 4 && w.rank == 4 && x.shape[1] == w.shape[0]
          raise ArgumentError, "expects x [N, Cin, H, W] and w [Cin, Cout, KH, KW], got #{x} and #{w}"
        end

        IR.check_window(w.shape[2..], stride, padding)
        unless output_padding >= 0 && output_padding < stride
          raise ArgumentError, "output_padding must be in 0...#{stride}, got #{output_padding}"
        end

        oh, ow = [0, 1].map { |i| ((x.shape[2 + i] - 1) * stride) - (2 * padding) + w.shape[2 + i] + output_padding }
        raise ArgumentError, "padding #{padding} leaves no output for #{x}" unless oh.positive? && ow.positive?

        Type.new(shape: [x.shape[0], w.shape[1], oh, ow], dtype: dtype)
      end
    end

    # The gradient of conv2d with respect to its weight: x [N, C, H, W] and
    # the output gradient g [N, Cout, OH, OW] give dw [Cout, C, KH, KW].
    define_op :conv2d_weight_grad do
      operands :x, :g
      attribute :kernel, :shape
      attribute :stride, :integer, default: 1
      attribute :padding, :integer, default: 0
      dtypes :float
      infer do |x, g, kernel:, stride:, padding:|
        dtype = Type.common_dtype(x, g)
        raise ArgumentError, "kernel must be [KH, KW], got #{kernel.inspect}" unless kernel.size == 2
        raise ArgumentError, "expects x [N, C, H, W] and g [N, Cout, OH, OW], got #{x} and #{g}" unless x.rank == 4 && g.rank == 4

        expected = [x.shape[0], g.shape[1], *IR.window_output(x, kernel, stride, padding)]
        raise ArgumentError, "g should have shape #{expected.inspect} for #{x}, got #{g}" unless g.shape == expected

        Type.new(shape: [g.shape[1], x.shape[1], *kernel], dtype: dtype)
      end
    end

    # Max pooling of x [N, C, H, W] over kernel [KH, KW] windows: padding
    # cells count as zeros. [N, C, OH, OW].
    define_op :maxpool2d do
      operands :x
      attribute :kernel, :shape
      attribute :stride, :integer
      attribute :padding, :integer, default: 0
      dtypes :float
      infer do |x, kernel:, stride:, padding:|
        raise ArgumentError, "kernel must be [KH, KW], got #{kernel.inspect}" unless kernel.size == 2
        raise ArgumentError, "expects x [N, C, H, W], got #{x}" unless x.rank == 4

        x.with_shape([*x.shape[0, 2], *IR.window_output(x, kernel, stride, padding)])
      end
    end

    # The gradient of maxpool2d with respect to its input, from the output
    # gradient g and the input x: each window's gradient goes to its first
    # maximum. Recomputes the maxima from x.
    define_op :maxpool2d_grad do
      operands :g, :x
      attribute :kernel, :shape
      attribute :stride, :integer
      attribute :padding, :integer, default: 0
      dtypes :float
      infer do |g, x, kernel:, stride:, padding:|
        Type.common_dtype(g, x)
        raise ArgumentError, "kernel must be [KH, KW], got #{kernel.inspect}" unless kernel.size == 2
        raise ArgumentError, "expects x [N, C, H, W], got #{x}" unless x.rank == 4

        expected = [*x.shape[0, 2], *IR.window_output(x, kernel, stride, padding)]
        raise ArgumentError, "g should have shape #{expected.inspect} for #{x}, got #{g}" unless g.shape == expected

        x
      end
    end

    class << self
      # Checks a sliding window's parameters.
      #
      # @param kernel [Array<Integer>] [KH, KW]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [void]
      # @raise [ArgumentError] unless the kernel and stride are positive and
      #   the padding is not negative
      # @private
      def check_window(kernel, stride, padding)
        raise ArgumentError, "kernel size must be positive, got #{kernel.inspect}" unless kernel.all?(&:positive?)
        raise ArgumentError, "stride must be positive, got #{stride}" unless stride.positive?
        raise ArgumentError, "padding must be >= 0, got #{padding}" if padding.negative?
      end

      # The output size [OH, OW] of a sliding window over x [N, C, H, W]:
      # (H + 2 padding - KH) / stride + 1, floored.
      #
      # @param x [Type]
      # @param kernel [Array<Integer>] [KH, KW]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [Array<Integer>]
      # @raise [ArgumentError] for bad parameters, or a window larger than
      #   the padded input
      # @private
      def window_output(x, kernel, stride, padding)
        check_window(kernel, stride, padding)
        sizes = [0, 1].map { |i| (x.shape[2 + i] + (2 * padding) - kernel[i]).div(stride) + 1 }
        raise ArgumentError, "a #{kernel.join("x")} window does not fit #{x} with padding #{padding}" unless sizes.all?(&:positive?)

        sizes
      end
    end
  end
end
