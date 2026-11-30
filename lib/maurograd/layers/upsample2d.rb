require_relative "../tensor"
require_relative "module"

module Maurograd
  module Layers
    # Nearest-neighbor upsampling of NCHW tensors by an integer factor:
    # each pixel becomes a scale x scale block. Followed by a Conv2D, it is
    # the usual alternative to ConvTranspose2D in decoders and UNets, free
    # of the checkerboard artifacts a strided transposed convolution can
    # leave. No parameters; see Tensor#upsample2d.
    class Upsample2D < Module
      attr_reader :scale

      # @param scale [Integer] the upsampling factor, positive
      # @raise [ArgumentError] for a scale that isn't a positive Integer
      def initialize(scale: 2)
        raise ArgumentError, "scale must be a positive Integer, got #{scale.inspect}" unless scale.is_a?(Integer) && scale.positive?

        @scale = scale
      end

      # @param input [Tensor] [N, C, H, W]
      # @return [Tensor] [N, C, H * scale, W * scale]
      def forward(input) = input.upsample2d(@scale)
    end
  end
end
