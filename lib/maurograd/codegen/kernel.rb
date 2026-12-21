module Maurograd
  module Codegen
    # A kernel in the kernel IR: a chain of elementwise ops over one
    # iteration shape, and reductions of its values, computed in one pass
    # over memory. Target-neutral: CEmitter writes it as C for the CPU
    # backend.
    #
    # Its values:
    # - inputs: arrays the kernel is called with, each of a given dtype,
    #   shape and layout (element strides); the kernel is generated for
    #   that layout, and Runner#accepts? checks it;
    # - views of inputs (broadcast_to, transpose, reshape of contiguous
    #   data, slice), which read the input's elements in place, as the
    #   backend's view kernels do;
    # - literals: 0-d constants (the IR's constant op);
    # - computed values: elementwise ops, broadcasting their operands as
    #   the backend's kernels do. Every computed value has the kernel's
    #   shape: one value per element of the iteration space;
    # - reductions (reduce_sum, reduce_max) of computed values over some of
    #   the kernel's axes, summed or maximized in the backend's order. They
    #   end the kernel: their results are only written out.
    # The outputs are computed values, each written to a fresh contiguous
    # array of the kernel's shape, and reductions, of theirs.
    #
    # @example exp(x * w + b), b broadcast along the rows
    #   k = Kernel.new("k0", [128, 64])
    #   x = k.input(:f32, [128, 64])
    #   w = k.input(:f32, [128, 64])
    #   b = k.input(:f32, [64])
    #   k.output(k.apply(:exp, k.apply(:add, k.apply(:mul, x, w), b)))
    class Kernel
      # Ops of one operand.
      UNARY = %i[neg abs exp log log1p sqrt tanh logistic sin cos relu pow cast].freeze

      # Ops of two operands, broadcasting.
      BINARY = %i[add sub mul div maximum minimum greater greater_equal relu_grad tanh_grad logistic_grad].freeze

      # Ops that read an input's elements in place.
      VIEWS = %i[broadcast_to transpose reshape slice].freeze

      # Reductions of computed values.
      REDUCTIONS = %i[reduce_sum reduce_max].freeze

      # Ops defined for f32 and f64 only, as in the backend.
      FLOAT_ONLY = %i[exp log log1p sqrt tanh logistic sin cos relu pow div relu_grad tanh_grad logistic_grad].freeze

      # The dtypes.
      DTYPES = %i[f32 f64 i32].freeze

      # A value of the kernel.
      #
      # - kind: :view (an input, or a view of one: input is its index,
      #   offset and strides in elements, 0 along broadcast axes), :literal
      #   (attrs[:value]), :op or :reduce (attrs: axes, sorted and
      #   non-negative, and keepdims);
      # - op, operands, attrs: what computes an :op value (or the view op);
      # - shape, dtype.
      Value = Struct.new(:id, :kind, :op, :operands, :attrs, :dtype, :shape, :input, :offset, :strides) do
        # @return [Integer] the number of elements
        def size = shape.inject(1, :*)

        # @return [String]
        def inspect = "%#{id}"
      end

      # An input: an array of this dtype, shape and layout.
      Input = Struct.new(:dtype, :shape, :strides)

      # @return [String] the kernel's name (unique among the kernels
      #   emitted together)
      attr_reader :name

      # @return [Array<Integer>] the iteration shape
      attr_reader :shape

      # @return [Array<Input>]
      attr_reader :inputs

      # @return [Array<Value>] every value, in order
      attr_reader :values

      # @return [Array<Value>] the values written out, in order
      attr_reader :outputs

      # @param name [String]
      # @param shape [Array<Integer>] the iteration shape
      def initialize(name, shape)
        raise ArgumentError, "kernel name #{name.inspect} isn't a C identifier" unless name.to_s.match?(/\A[A-Za-z_]\w*\z/)
        raise ArgumentError, "bad shape #{shape.inspect}" unless shape.is_a?(Array) && shape.all? { |d| d.is_a?(Integer) && d >= 0 }

        @name = name.to_s
        @shape = shape.dup.freeze
        @inputs = []
        @values = []
        @outputs = []
      end

      # @return [Integer] the number of elements of the iteration space
      def size = shape.inject(1, :*)

      # Adds an input.
      #
      # @param dtype [Symbol]
      # @param shape [Array<Integer>]
      # @param strides [Array<Integer>] in elements (default: contiguous)
      # @return [Value] the input, a view of itself
      def input(dtype, shape, strides = Kernel.contiguous_strides(shape))
        check_dtype(dtype)
        raise ArgumentError, "strides #{strides.inspect} don't fit shape #{shape.inspect}" unless strides.size == shape.size

        @inputs << Input.new(dtype, shape.dup.freeze, strides.dup.freeze)
        add(:view, nil, [], {}, dtype, shape, input: @inputs.size - 1, offset: 0, strides: strides.dup)
      end

      # Adds a literal: a 0-d constant.
      #
      # @param value [Numeric]
      # @param dtype [Symbol]
      # @return [Value]
      def literal(value, dtype)
        check_dtype(dtype)
        raise ArgumentError, "#{value.inspect} isn't a number" unless value.is_a?(Numeric)
        raise ArgumentError, "#{value} is not an i32 value" if dtype == :i32 && !(value.is_a?(Integer) && value.between?(-2**31, 2**31 - 1))

        add(:literal, nil, [], {value: value}, dtype, [])
      end

      # Applies an op: an elementwise op (UNARY, BINARY), whose result has
      # the kernel's shape, a view op (VIEWS) of an input or literal, or a
      # reduction (REDUCTIONS) of a computed value, which can only be
      # written out.
      #
      # @param op [Symbol]
      # @param operands [Array<Value>]
      # @param attrs [Hash] the op's attributes (as the IR's: exponent:,
      #   dtype:, shape:, perm:, axis:, start:, stop:, axes:, keepdims:)
      # @return [Value]
      # @raise [ArgumentError] for what the kernel can't compute
      def apply(op, *operands, **attrs)
        operands.each do |v|
          raise ArgumentError, "#{v.inspect} isn't a value of kernel #{name}" unless v.is_a?(Value) && @values[v.id].equal?(v)
          raise ArgumentError, "#{op} of reduction #{v.inspect}: a reduction is only written out" if v.kind == :reduce
        end
        if VIEWS.include?(op)
          view(op, operands, attrs)
        elsif UNARY.include?(op) || BINARY.include?(op)
          elementwise(op, operands, attrs)
        elsif REDUCTIONS.include?(op)
          reduction(op, operands, attrs)
        else
          raise ArgumentError, "a kernel can't compute #{op}"
        end
      end

      # Writes a computed value or a reduction out.
      #
      # @param value [Value]
      # @return [Value]
      def output(value)
        raise ArgumentError, "only computed values and reductions are written out, not #{value.kind}s" unless value.kind == :op || value.kind == :reduce
        raise ArgumentError, "#{value.inspect} is already an output" if @outputs.include?(value)

        @outputs << value
        value
      end

      # The kernel, printed.
      #
      # @return [String]
      def to_s
        lines = ["kernel @#{name} [#{shape.join("x")}] {"]
        @values.each do |v|
          rhs = case v.kind
          when :literal then "literal #{v.attrs[:value]}"
          when :view then v.op ? "#{v.op}(#{v.operands.map(&:inspect).join(", ")}#{attrs_s(v.attrs)})" : "input #{v.input}"
          else "#{v.op}(#{v.operands.map(&:inspect).join(", ")}#{attrs_s(v.attrs)})"
          end
          layout = (v.kind == :view) ? " @#{v.offset}+#{v.strides.inspect}" : ""
          lines << "  #{v.inspect} = #{rhs} : #{v.dtype}#{v.shape.inspect}#{layout}"
        end
        lines << "  return #{@outputs.map(&:inspect).join(", ")}"
        lines << "}"
        lines.join("\n")
      end

      # Contiguous strides, in elements, of a shape.
      #
      # @param shape [Array<Integer>]
      # @return [Array<Integer>]
      def self.contiguous_strides(shape)
        stride = 1
        shape.reverse.map { |d| stride.tap { stride *= d } }.reverse
      end

      # The broadcast shape of two shapes (NumPy's rules), or nil.
      #
      # @return [Array<Integer>, nil]
      def self.broadcast_shape(a, b)
        n = [a.size, b.size].max
        a = [1] * (n - a.size) + a
        b = [1] * (n - b.size) + b
        a.zip(b).map do |x, y|
          return nil unless x == y || x == 1 || y == 1
          (x == 1) ? y : x
        end
      end

      private

      def add(kind, op, operands, attrs, dtype, shape, input: nil, offset: nil, strides: nil)
        value = Value.new(@values.size, kind, op, operands, attrs, dtype, shape.dup.freeze, input, offset, strides&.freeze)
        @values << value
        value
      end

      def check_dtype(dtype)
        raise ArgumentError, "unknown dtype #{dtype.inspect} (#{DTYPES.join(", ")})" unless DTYPES.include?(dtype)
      end

      def attrs_s(attrs) = attrs.empty? ? "" : ", " + attrs.map { |k, v| "#{k}: #{v.inspect}" }.join(", ")

      def elementwise(op, operands, attrs)
        arity = UNARY.include?(op) ? 1 : 2
        raise ArgumentError, "#{op} takes #{arity} operand#{"s" if arity > 1}, got #{operands.size}" unless operands.size == arity

        dtypes = operands.map(&:dtype).uniq
        raise ArgumentError, "#{op}: dtypes differ: #{dtypes.join(", ")}" unless dtypes.size == 1
        dtype = dtypes.first
        raise ArgumentError, "#{op} needs f32 or f64, got #{dtype}" if FLOAT_ONLY.include?(op) && dtype == :i32

        expected = {pow: %i[exponent], cast: %i[dtype]}.fetch(op, [])
        raise ArgumentError, "#{op} takes attributes #{expected.inspect}, got #{attrs.keys.inspect}" unless attrs.keys.sort == expected.sort
        raise ArgumentError, "pow's exponent must be a number" if op == :pow && !attrs[:exponent].is_a?(Numeric)
        check_dtype(attrs[:dtype]) if op == :cast

        result_shape = operands.map(&:shape).inject { |a, b| Kernel.broadcast_shape(a, b) or raise ArgumentError, "#{op}: shapes #{a.inspect} and #{b.inspect} don't broadcast" }
        unless result_shape == shape
          raise ArgumentError, "#{op} gives shape #{result_shape.inspect}, not the kernel's #{shape.inspect}: every computed value has the kernel's shape"
        end

        add(:op, op, operands, attrs, (op == :cast) ? attrs[:dtype] : dtype, shape)
      end

      def reduction(op, operands, attrs)
        raise ArgumentError, "#{op} takes 1 operand, got #{operands.size}" unless operands.size == 1
        x = operands.first
        raise ArgumentError, "#{op} of a #{x.kind}: a kernel reduces computed values only" unless x.kind == :op
        raise ArgumentError, "#{op} takes attributes [:axes, :keepdims], got #{attrs.keys.inspect}" unless attrs.keys.sort == %i[axes keepdims]

        axes, keepdims = attrs.values_at(:axes, :keepdims)
        unless axes.is_a?(Array) && !axes.empty? && axes == axes.uniq.sort && axes.all? { |a| a.is_a?(Integer) && a.between?(0, shape.size - 1) }
          raise ArgumentError, "#{op}: axes #{axes.inspect} aren't sorted axes of the kernel's shape #{shape.inspect}"
        end
        raise ArgumentError, "#{op}: keepdims must be true or false" unless keepdims == true || keepdims == false

        reduced = shape.each_with_index.filter_map do |d, i|
          next d unless axes.include?(i)

          1 if keepdims
        end
        add(:reduce, op, operands, {axes: axes.dup.freeze, keepdims: keepdims}, x.dtype, reduced)
      end

      def view(op, operands, attrs)
        raise ArgumentError, "#{op} takes 1 operand, got #{operands.size}" unless operands.size == 1
        x = operands.first
        raise ArgumentError, "#{op} of a computed value: a kernel views inputs only" if x.kind == :op

        if x.kind == :literal
          raise ArgumentError, "only broadcast_to applies to a literal" unless op == :broadcast_to
          return add(:literal, nil, [], x.attrs, x.dtype, broadcast_target(x, attrs))
        end

        new_shape, strides, offset = case op
        when :broadcast_to
          target = broadcast_target(x, attrs)
          lead = target.size - x.shape.size
          [target, Array.new(target.size) { |i| (i < lead || x.shape[i - lead] == 1) ? 0 : x.strides[i - lead] }, x.offset]
        when :transpose
          perm = attrs.fetch(:perm)
          raise ArgumentError, "bad perm #{perm.inspect} for rank #{x.shape.size}" unless perm.sort == (0...x.shape.size).to_a
          [perm.map { |i| x.shape[i] }, perm.map { |i| x.strides[i] }, x.offset]
        when :reshape
          target = attrs.fetch(:shape)
          raise ArgumentError, "reshape: #{x.size} elements can't take shape #{target.inspect}" unless target.inject(1, :*) == x.size
          raise ArgumentError, "reshape of a non-contiguous view: the backend copies it, a kernel can't" unless contiguous?(x)
          [target, Kernel.contiguous_strides(target), x.offset]
        when :slice
          axis, start, stop = attrs.values_at(:axis, :start, :stop)
          raise ArgumentError, "bad slice #{attrs.inspect} of shape #{x.shape.inspect}" unless axis.between?(0, x.shape.size - 1) && start.between?(0, stop) && stop <= x.shape[axis]
          sliced = x.shape.dup
          sliced[axis] = stop - start
          [sliced, x.strides, x.offset + start * x.strides[axis]]
        end
        add(:view, op, [x], attrs, x.dtype, new_shape, input: x.input, offset: offset, strides: strides)
      end

      def broadcast_target(x, attrs)
        target = attrs.fetch(:shape)
        unless Kernel.broadcast_shape(x.shape, target) == target && x.shape.size <= target.size
          raise ArgumentError, "broadcast_to: shape #{x.shape.inspect} doesn't broadcast to #{target.inspect}"
        end
        target
      end

      # As the backend decides (mg_contiguous): size-1 axes don't count.
      def contiguous?(x)
        stride = 1
        x.shape.zip(x.strides).reverse_each do |d, s|
          return false if d != 1 && s != stride
          stride *= d
        end
        true
      end
    end
  end
end
