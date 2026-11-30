require_relative "../ops/elementwise"
require_relative "module"

module Maurograd
  module Layers
    # Activation layers without parameters, for use in Sequential; in a
    # custom Module's forward, calling x.sigmoid, x.tanh or x.silu directly
    # is the same thing. (ReLU has its own file, and a C kernel.)

    # Logistic sigmoid, 1 / (1 + e^-x).
    class Sigmoid < Module
      # (see LeakyReLU#forward)
      def forward(input) = input.sigmoid
    end

    # Hyperbolic tangent.
    class Tanh < Module
      # (see LeakyReLU#forward)
      def forward(input) = input.tanh
    end

    # SiLU / swish: x * sigmoid(x).
    class SiLU < Module
      # (see LeakyReLU#forward)
      def forward(input) = input.silu
    end

    # Leaky ReLU, with a fixed negative slope (default 0.01).
    class LeakyReLU < Module
      attr_reader :negative_slope

      # @param negative_slope [Float] the slope for x <= 0
      def initialize(negative_slope: 0.01)
        @negative_slope = negative_slope
      end

      # @param input [Tensor]
      # @return [Tensor] of the input's shape
      def forward(input) = input.leaky_relu(negative_slope: @negative_slope)
    end

    # Softplus, log(1 + e^x): a smooth, positive ReLU.
    class Softplus < Module
      # (see LeakyReLU#forward)
      def forward(input) = input.softplus
    end
  end
end
