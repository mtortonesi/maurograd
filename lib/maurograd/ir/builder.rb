module Maurograd
  module IR
    # Builds a function one operation at a time, checking each one: its
    # operands must be values of this function, its attributes are
    # normalized, and its result types inferred, by the op's definition.
    #
    #   f = IR::Builder.function(:forward, x: IR.f32(32, 128), w: IR.f32(128, 64)) do |b, x, w|
    #     b.tanh(b.matmul(x, w))
    #   end
    #
    # Every op of the registry is a method: operands positionally,
    # attributes as keywords. It returns the result Value (or an Array of
    # them, for ops with several results).
    class Builder
      # Builds a function from a block.
      #
      # @param name [Symbol, String] the function's name
      # @param registry [Registry] where the ops come from
      # @param params [Hash{Symbol => Type}] the parameters, by name (the
      #   names only document the block)
      # @yieldparam builder [Builder]
      # @yieldparam values [Array<Value>] the parameters
      # @yieldreturn [Value, Array<Value>] the values to return
      # @return [Function] the function, verified
      def self.function(name, registry: IR.registry, **params)
        builder = new(registry: registry)
        values = params.values.map { |type| builder.param(type) }
        builder.finish(name, yield(builder, *values))
      end

      # @return [Registry]
      attr_reader :registry

      # @param registry [Registry] where the ops come from
      def initialize(registry: IR.registry)
        @registry = registry
        @params = []
        @body = []
        @types = {}
      end

      # Adds a parameter.
      #
      # @param type [Type]
      # @return [Value]
      def param(type)
        value = new_value(type)
        @params << value
        value
      end

      # Appends an operation.
      #
      # @param op [Symbol, OpDef] the op, or its name in the registry
      # @param operands [Array<Value>]
      # @param attrs [Hash{Symbol => Object}]
      # @return [Value, Array<Value>] the result, or the results if several
      # @raise [ArgumentError] for operands or attributes the op rejects
      # @raise [KeyError] for an unknown op name
      def emit(op, *operands, **attrs)
        op = registry.fetch(op) if op.is_a?(Symbol)
        operands.each do |operand|
          unless operand.is_a?(Value) && @types[operand.id] == operand.type
            raise ArgumentError, "#{op.name}: operand #{operand.inspect} is not a value of this function"
          end
        end

        types = operands.map(&:type)
        attrs = op.normalize_attrs(types, attrs)
        results = op.infer(types, attrs).map { |type| new_value(type) }
        @body << Operation.new(op: op, operands: operands, attrs: attrs, results: results)
        (results.size == 1) ? results.first : results
      end

      # Ends the function.
      #
      # @param name [Symbol, String]
      # @param returns [Value, Array<Value>]
      # @return [Function] the function, verified
      # @raise [VerificationError] if it is malformed
      def finish(name, returns)
        returns = [returns] unless returns.is_a?(Array)
        Verifier.verify!(Function.new(name: name, params: @params, body: @body, returns: returns))
      end

      # Ops are methods: b.add(x, y) is b.emit(:add, x, y).
      #
      # @private
      def method_missing(name, *operands, **attrs)
        return super unless registry.key?(name)

        emit(name, *operands, **attrs)
      end

      # @private
      def respond_to_missing?(name, include_private = false) = registry.key?(name) || super

      private

      def new_value(type)
        value = Value.new(id: @types.size, type: type)
        @types[value.id] = type
        value
      end
    end
  end
end
