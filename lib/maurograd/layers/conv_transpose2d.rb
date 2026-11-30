require_relative "../tensor"
require_relative "../ops/conv_transpose2d"
require_relative "../utils/utils"
require_relative "module"

module Maurograd
  module Layers
    # A transposed convolution layer (see Ops::ConvTranspose2D): upsamples
    # feature maps by `stride`, the decoder's counterpart of a strided
    # Conv2D.
    #
    #   # [N, 64, 7, 7] -> [N, 32, 14, 14] -> [N, 1, 28, 28]
    #   ConvTranspose2D.new(64, 32, 4, stride: 2, padding: 1)
    #   ConvTranspose2D.new(32, 1, 4, stride: 2, padding: 1)
    #
    # Weights have shape [Cin, Cout, Kh, Kw], as in PyTorch, so the layer
    # is the transpose of a Conv2D(out_channels, in_channels, ...).
    #
    # Initialization: He (std = sqrt(2 / fan_in)), with fan_in the number
    # of products summed into each output pixel. A kernel copy lands every
    # `stride` pixels, so each output pixel gets about (Kh / stride) *
    # (Kw / stride) of them per input channel:
    # fan_in = in_channels * Kh * Kw / stride^2.
    class ConvTranspose2D < Module
      attr_accessor :weights, :bias, :stride, :padding, :output_padding

      # @param in_channels [Integer] Cin
      # @param out_channels [Integer] Cout
      # @param kernel_size [Integer, Array<Integer>] e.g. 4, or [kh, kw]
      # @param stride [Integer] the upsampling factor
      # @param padding [Integer] cropped from each border of the output
      # @param output_padding [Integer] in 0...stride, added at the bottom and right
      # @param seed [Integer, nil] for reproducible weight initialization
      def initialize(in_channels, out_channels, kernel_size, stride: 1, padding: 0, output_padding: 0, seed: nil)
        @stride = stride
        @padding = padding
        @output_padding = output_padding
        kh, kw = kernel_size.is_a?(Integer) ? [kernel_size, kernel_size] : kernel_size

        fan_in = [in_channels * kh * kw / (stride * stride).to_f, 1.0].max
        weight = Maurograd::Utils.rand_norm(in_channels, out_channels, kh, kw, std: Math.sqrt(2.0 / fan_in), seed: seed)
        @weights = Maurograd::Tensor.new(weight, requires_grad: true)
        @bias = Maurograd::Tensor.new(Numo::SFloat.zeros(out_channels), requires_grad: true)
      end

      # @param input [Tensor] [N, Cin, H, W]
      # @return [Tensor] [N, Cout, OH, OW], OH = (H - 1) stride - 2 padding + Kh + output_padding
      # @raise [ArgumentError] for an input that doesn't match the weights
      def forward(input)
        Maurograd::Ops::ConvTranspose2D.apply(input, @weights, @bias,
          stride: @stride, padding: @padding, output_padding: @output_padding)
      end
    end
  end
end
