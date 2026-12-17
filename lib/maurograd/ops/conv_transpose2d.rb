require_relative "../tensor"

module Maurograd
  module Ops
    # Transposed convolution ("deconvolution", though nothing is inverted):
    # the upsampling layer of convolutional decoders and GAN generators.
    #
    # A stride-s convolution maps an image of size OH to one of size
    # H = (OH + 2 padding - K) / s + 1; its transpose goes the other way,
    # with the same weight shape, read as [Cin, Cout, Kh, Kw]:
    #
    #   OH = (H - 1) s - 2 padding + K + output_padding
    #
    # Each input pixel spreads a K x K copy of the kernel, scaled by its
    # value, onto the output, with copies s pixels apart, summed where
    # they overlap; padding crops the borders of the result. output_padding
    # (less than s) adds rows and columns at the bottom and right, to pick
    # among the output sizes that the forward convolution maps to the same
    # H: a stride-2, K = 4, padding 1 layer doubles 7 to 14, and 14 to 28.
    #
    # It is the gradient of a convolution with respect to its input, which
    # is how both backends compute it; and its own gradients are
    # convolutions: dx = conv2d(dy, w), and dw is a convolution's weight
    # gradient with dy as the input and x as the output's gradient.
    class ConvTranspose2D
      # A transposed convolution (Tensor#conv_transpose2d,
      # Layers::ConvTranspose2D).
      #
      # @param input [Tensor] [N, Cin, H, W]
      # @param weight [Tensor] [Cin, Cout, Kh, Kw]
      # @param bias [Tensor, nil] [Cout]
      # @param stride [Integer] positive
      # @param padding [Integer] non-negative, cropped from each border of the output
      # @param output_padding [Integer] in 0...stride, added at the bottom and right
      # @return [Tensor] [N, Cout, OH, OW], OH = (H - 1) stride - 2 padding + Kh + output_padding
      # @raise [ArgumentError] for inconsistent shapes or arguments, or no output left
      def self.apply(input, weight, bias = nil, stride: 1, padding: 0, output_padding: 0)
        new(input, weight, bias, stride: stride, padding: padding, output_padding: output_padding).forward
      end

      # [OH, OW] for an input [N, Cin, H, W] and a weight [Cin, Cout, Kh, Kw].
      #
      # @param input_shape [Array<Integer>] [N, Cin, H, W]
      # @param weight_shape [Array<Integer>] [Cin, Cout, Kh, Kw]
      # @param stride [Integer]
      # @param padding [Integer]
      # @param output_padding [Integer]
      # @return [Array<Integer>] [OH, OW]
      def self.output_size(input_shape, weight_shape, stride, padding, output_padding)
        _, _, h, w = input_shape
        _, _, kh, kw = weight_shape
        [(h - 1) * stride - 2 * padding + kh + output_padding,
          (w - 1) * stride - 2 * padding + kw + output_padding]
      end

      attr_reader :inputs, :stride, :padding, :output_padding

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(input, weight, bias = nil, stride: 1, padding: 0, output_padding: 0)
        unless input.ndim == 4 && weight.ndim == 4 && input.shape[1] == weight.shape[0]
          raise ArgumentError, "conv_transpose2d expects input [N, Cin, H, W] and weight [Cin, Cout, Kh, Kw], " \
            "got #{input.shape.inspect} and #{weight.shape.inspect}"
        end
        unless stride.is_a?(Integer) && stride.positive? && padding.is_a?(Integer) && padding >= 0
          raise ArgumentError, "stride must be a positive Integer and padding a non-negative one"
        end
        unless output_padding.is_a?(Integer) && output_padding >= 0 && output_padding < stride
          raise ArgumentError, "output_padding must be an Integer in 0...stride, got #{output_padding.inspect}"
        end
        if bias && bias.shape != [weight.shape[1]]
          raise ArgumentError, "bias must have shape [#{weight.shape[1]}], got #{bias.shape.inspect}"
        end
        oh, ow = self.class.output_size(input.shape, weight.shape, stride, padding, output_padding)
        unless oh.positive? && ow.positive?
          raise ArgumentError, "padding #{padding} leaves no output for input #{input.shape.inspect}"
        end

        @inputs = [input, weight, bias].compact
        @stride = stride
        @padding = padding
        @output_padding = output_padding
      end

      # (see Maurograd::Ops: the old op protocol)
      def forward
        input, weight, bias = @inputs
        @backend = Ops.backend_of(*@inputs)
        out_data, @ctx = @backend.conv_transpose2d_forward(input.data, weight.data, bias&.data, @stride, @padding, @output_padding)

        requires_grad = Ops.requires_grad?(*@inputs)
        @ctx = nil unless requires_grad
        out = Tensor.new(out_data, requires_grad: requires_grad, backend: @backend)
        out.creator = self if requires_grad
        out
      end

      # (see Maurograd::Ops: the old op protocol)
      def backward(grad_output)
        input, weight, bias = @inputs
        go = grad_output.is_a?(Tensor) ? grad_output.data : grad_output
        want_db = bias&.requires_grad || false
        dx, dw, db = @backend.conv_transpose2d_backward(@ctx, go,
          want_dx: input.requires_grad, want_dw: weight.requires_grad, want_db: want_db)

        input.accumulate_grad(dx) if input.requires_grad
        weight.accumulate_grad(dw) if weight.requires_grad
        bias.accumulate_grad(db) if want_db
      end
    end
  end
end
