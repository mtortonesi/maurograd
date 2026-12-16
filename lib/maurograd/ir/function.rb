module Maurograd
  module IR
    # An SSA value: defined once, by a function parameter or an operation's
    # result, and identified by an id unique within its function.
    Value = Data.define(:id, :type)

    class Value
      # @param id [Integer] >= 0, unique within the function
      # @param type [Type]
      # @raise [ArgumentError] for a negative or non-Integer id, or a type
      #   that is not a Type
      def initialize(id:, type:)
        raise ArgumentError, "value id must be a non-negative Integer, got #{id.inspect}" unless id.is_a?(Integer) && id >= 0
        raise ArgumentError, "value type must be an IR::Type, got #{type.inspect}" unless type.is_a?(Type)

        super
      end

      # @return [Array<Integer>] the shape of the value's type
      def shape = type.shape

      # @return [Symbol] the dtype of the value's type
      def dtype = type.dtype

      # @return [String] the value as the printer writes it, e.g. "%3"
      def to_s = "%#{id}"
    end

    # One step of a function: an op applied to operand values, with
    # attributes, defining result values.
    #
    # The op is anything with a #name (a Symbol); op definitions from the
    # registry fill that role. Attributes are a Hash from Symbol to plain
    # data (Integer, Float, true, false, nil, Symbol, String, or Arrays of
    # them), deep-frozen, so that equal operations compare and hash equal.
    Operation = Data.define(:op, :operands, :attrs, :results)

    class Operation
      # @param op [#name] the operation's definition
      # @param operands [Array<Value>]
      # @param attrs [Hash{Symbol => Object}] copied and deep-frozen
      # @param results [Array<Value>]
      # @raise [ArgumentError] for arguments of the wrong kind
      def initialize(op:, operands:, results:, attrs: {})
        raise ArgumentError, "op must respond to #name, got #{op.inspect}" unless op.respond_to?(:name) && op.name.is_a?(Symbol)

        super(
          op: op,
          operands: IR.value_list(operands, "operands"),
          attrs: IR.freeze_attrs(attrs),
          results: IR.value_list(results, "results")
        )
      end

      # @return [Symbol] the op's name
      def name = op.name

      # @return [String] the operation as the printer writes it
      def to_s = Printer.operation(self)
    end

    # A function: typed parameters, a body of operations in execution
    # order, and the values it returns.
    Function = Data.define(:name, :params, :body, :returns)

    class Function
      # @param name [Symbol, String]
      # @param params [Array<Value>]
      # @param body [Array<Operation>]
      # @param returns [Array<Value>]
      # @raise [ArgumentError] for arguments of the wrong kind
      def initialize(name:, params:, body:, returns:)
        raise ArgumentError, "function name must be a Symbol or String, got #{name.inspect}" unless name.is_a?(Symbol) || name.is_a?(String)
        unless body.is_a?(Array) && body.all?(Operation)
          raise ArgumentError, "body must be an Array of IR::Operation, got #{body.inspect}"
        end

        super(
          name: name.to_sym,
          params: IR.value_list(params, "params"),
          body: body.dup.freeze,
          returns: IR.value_list(returns, "returns")
        )
      end

      # @return [String] the function as the printer writes it
      def to_s = Printer.function(self)
    end

    # The kinds of objects an attribute value may be made of.
    ATTRIBUTE_SCALARS = [Integer, Float, TrueClass, FalseClass, NilClass, Symbol, String].freeze

    class << self
      # A frozen copy of an Array of Values.
      #
      # @param values [Array<Value>]
      # @param what [String] what the values are, for the error message
      # @return [Array<Value>]
      # @raise [ArgumentError] if values is not an Array of Values
      # @private
      def value_list(values, what)
        raise ArgumentError, "#{what} must be an Array of IR::Value, got #{values.inspect}" unless values.is_a?(Array) && values.all?(Value)

        values.dup.freeze
      end

      # A deep-frozen copy of an attribute Hash.
      #
      # @param attrs [Hash{Symbol => Object}]
      # @return [Hash{Symbol => Object}]
      # @raise [ArgumentError] for a key that is not a Symbol, or a value
      #   that is not plain data
      # @private
      def freeze_attrs(attrs)
        raise ArgumentError, "attrs must be a Hash, got #{attrs.inspect}" unless attrs.is_a?(Hash)

        attrs.to_h do |key, value|
          raise ArgumentError, "attribute names must be Symbols, got #{key.inspect}" unless key.is_a?(Symbol)

          [key, freeze_attribute(key, value)]
        end.freeze
      end

      private

      def freeze_attribute(key, value)
        case value
        when Array then value.map { |v| freeze_attribute(key, v) }.freeze
        when String then value.dup.freeze
        when *ATTRIBUTE_SCALARS then value
        else
          raise ArgumentError, "attribute #{key} must be plain data (#{ATTRIBUTE_SCALARS.join(", ")} or Arrays of them), got #{value.class}"
        end
      end
    end
  end
end
