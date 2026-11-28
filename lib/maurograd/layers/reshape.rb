require_relative "../ops/reshape"
require_relative "module"

module Maurograd
  module Layers
    # Reshapes each sample, keeping the batch axis: the inverse of Flatten,
    # e.g. a convolutional decoder's dense output into feature maps.
    #
    #   Sequential.new(Linear.new(16, 64 * 7 * 7), Reshape.new(64, 7, 7),
    #                  ConvTranspose2D.new(64, 32, 4, stride: 2, padding: 1), ...)
    #
    # One dimension may be -1, inferred from the others.
    class Reshape < Module
      attr_reader :shape

      def initialize(*shape)
        @shape = shape.flatten
      end

      def forward(input)
        input.reshape(input.shape[0], *@shape)
      end
    end
  end
end
