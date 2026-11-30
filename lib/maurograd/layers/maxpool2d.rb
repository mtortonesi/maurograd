require_relative "../ops/maxpool2d"
require_relative "module"

module Maurograd
  module Layers
    # Max pooling of NCHW tensors (see Ops::MaxPool2D).
    #
    #   MaxPool2D.new(2)   # [N, C, 28, 28] -> [N, C, 14, 14]
    class MaxPool2D < Module
      # @param kernel_size [Integer, Array<Integer>] K, or [KH, KW]
      # @param stride [Integer, nil] the step between windows; KH if nil
      # @param padding [Integer] zeros added on each side of H and W
      def initialize(kernel_size, stride: nil, padding: 0)
        @kh, @kw = kernel_size.is_a?(Integer) ? [kernel_size, kernel_size] : kernel_size
        @stride = stride || @kh
        @padding = padding
      end

      # @param input [Tensor] [N, C, H, W]
      # @return [Tensor] [N, C, OH, OW]
      def forward(input)
        Maurograd::Ops::MaxPool2D.apply(input, @kh, @kw, @stride, @padding)
      end
    end
  end
end
