module Maurograd
  module IR
    # The element types of IR values: f32 is the working precision, f64 is
    # for tests (gradient checks), i32 for indices.
    DTYPES = %i[f32 f64 i32].freeze

    # The floating-point dtypes, the ones math functions accept.
    FLOAT_DTYPES = %i[f32 f64].freeze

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

      # @return [Boolean] whether the dtype is a floating-point one
      def float? = FLOAT_DTYPES.include?(dtype)

      # @return [String] the type as the printer writes it, e.g. "f32[2,3]"
      def to_s = "#{dtype}[#{shape.join(",")}]"

      # The most types Type.intern keeps (then it starts afresh).
      INTERNED_LIMIT = 4096

      # The canonical Type of a shape and dtype: the same object for equal
      # arguments (while fewer than INTERNED_LIMIT types are kept), so that
      # caches can compare types by identity (see Eager::Emitter).
      #
      # @param shape [Array<Integer>]
      # @param dtype [Symbol]
      # @return [Type]
      # @raise [ArgumentError] for a malformed shape or an unknown dtype
      def self.intern(shape, dtype)
        table = (@interned ||= {})
        table[[shape, dtype]] || begin
          type = new(shape: shape, dtype: dtype)
          table.clear if table.size >= INTERNED_LIMIT
          table[[type.shape, dtype]] = type
        end
      end

      # The canonical object for this type (see Type.intern).
      #
      # @return [Type]
      def interned = Type.intern(shape, dtype)

      # @param shape [Array<Integer>]
      # @return [Type] a type with this dtype and the given shape
      def with_shape(shape) = Type.new(shape: shape, dtype: dtype)

      # The type of a reduction of this type over some axes.
      #
      # @param axes [Array<Integer>] non-negative axes, each < rank
      # @param keepdims [Boolean] keep the reduced axes, with size 1
      # @return [Type]
      def reduce(axes, keepdims: false)
        kept = shape.each_with_index.filter_map do |d, i|
          if !axes.include?(i) then d
          elsif keepdims then 1
          end
        end
        with_shape(kept)
      end

      # The type of an elementwise operation on operands of these types,
      # under NumPy's broadcasting rules: shapes are aligned on their last
      # axes, and each axis must have equal sizes or a size of 1 (which
      # stretches). Operands must share their dtype.
      #
      # @param types [Array<Type>]
      # @return [Type]
      # @raise [ArgumentError] for different dtypes or shapes that do not
      #   broadcast
      def self.broadcast(*types)
        dtype = common_dtype(*types)
        shape = IR.broadcast_shapes(*types.map(&:shape))
        raise ArgumentError, "cannot broadcast #{types.join(" with ")}" if shape.nil?

        Type.new(shape: shape, dtype: dtype)
      end

      # The dtype all the types share.
      #
      # @param types [Array<Type>] at least one
      # @return [Symbol]
      # @raise [ArgumentError] if their dtypes differ
      def self.common_dtype(*types)
        dtypes = types.map(&:dtype).uniq
        raise ArgumentError, "operand dtypes differ: #{types.join(", ")}" if dtypes.size > 1

        dtypes.first
      end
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

      # The shape that shapes broadcast to (see Type.broadcast).
      #
      # @param shapes [Array<Array<Integer>>]
      # @return [Array<Integer>, nil] nil if the shapes do not broadcast
      def broadcast_shapes(*shapes)
        rank = shapes.map(&:size).max || 0
        (0...rank).map do |i|
          sizes = shapes.filter_map { |s| s[i - rank + s.size] if i >= rank - s.size }
          stretched = sizes.reject { |d| d == 1 }.uniq
          return nil if stretched.size > 1

          stretched.first || 1
        end
      end
    end
  end
end
