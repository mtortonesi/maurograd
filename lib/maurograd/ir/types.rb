module Maurograd
  module IR
    # The element types of IR values: f32 is the working precision, f64 is
    # for tests (gradient checks), i32 for indices.
    DTYPES = %i[f32 f64 i32].freeze

    # The type of an IR value: an element type and a concrete shape.
    #
    #   IR::Type.new([32, 128], :f32).to_s  # => "f32[32,128]"
    #   IR.f32(32, 128)                     # the same type
    #   IR.f32                              # a scalar: f32[]
    Type = Data.define(:shape, :dtype)

    class Type
      # @param shape [Array<Integer>] dimensions, each >= 0 (copied and frozen)
      # @param dtype [Symbol] one of DTYPES
      # @raise [ArgumentError] for a malformed shape or an unknown dtype
      def initialize(shape:, dtype:)
        unless shape.is_a?(Array) && shape.all? { |d| d.is_a?(Integer) && d >= 0 }
          raise ArgumentError, "shape must be an Array of non-negative Integers, got #{shape.inspect}"
        end
        unless DTYPES.include?(dtype)
          raise ArgumentError, "unknown dtype #{dtype.inspect} (expected one of #{DTYPES.join(", ")})"
        end

        super(shape: shape.dup.freeze, dtype: dtype)
      end

      # @return [Integer] the number of dimensions
      def rank = shape.size

      # @return [Integer] the number of elements
      def size = shape.reduce(1, :*)

      # @return [Boolean] whether the type has no dimensions
      def scalar? = shape.empty?

      # @return [String] the type as the printer writes it, e.g. "f32[2,3]"
      def to_s = "#{dtype}[#{shape.join(",")}]"
    end

    class << self
      # @param shape [Array<Integer>] dimensions, as arguments or one Array
      # @return [Type] an f32 type of that shape
      def f32(*shape) = Type.new(shape: shape.flatten, dtype: :f32)

      # @param shape [Array<Integer>] dimensions, as arguments or one Array
      # @return [Type] an f64 type of that shape
      def f64(*shape) = Type.new(shape: shape.flatten, dtype: :f64)

      # @param shape [Array<Integer>] dimensions, as arguments or one Array
      # @return [Type] an i32 type of that shape
      def i32(*shape) = Type.new(shape: shape.flatten, dtype: :i32)
    end
  end
end
