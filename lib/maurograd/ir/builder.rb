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
    #
    # A builder made with a `decompose` predicate replaces the ops it
    # selects (among those with a decomposition) with their decomposition,
    # as it emits them: decompositions are written against this same
    # interface, so they may use ops that get decomposed in turn.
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
      # @param decompose [#call, nil] called with an OpDef: whether to
      #   emit the op's decomposition instead of the op (only for ops that
      #   have one)
      def initialize(registry: IR.registry, decompose: nil)
        @registry = registry
        @decompose = decompose
        @params = []
        @body = []
        @types = {}
        @definitions = {}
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
      # @raise [Error] for a decomposition whose results do not have the
      #   op's result types
      def emit(op, *operands, **attrs)
        op = registry.fetch(op) if op.is_a?(Symbol)
        operands.each do |operand|
          unless operand.is_a?(Value) && @types[operand.id] == operand.type
            raise ArgumentError, "#{op.name}: operand #{operand.inspect} is not a value of this function"
          end
        end

        types = operands.map(&:type)
        attrs = op.normalize_attrs(types, attrs)
        result_types = op.infer(types, attrs)
        return decomposition(op, operands, attrs, result_types) if op.decompose_rule && @decompose&.call(op)

        results = result_types.map { |type| new_value(type) }
        operation = Operation.new(op: op, operands: operands, attrs: attrs, results: results)
        @body << operation
        results.each { |result| @definitions[result.id] = operation }
        (results.size == 1) ? results.first : results
      end

      # The operation that computed a value of this builder.
      #
      # @param value [Value]
      # @return [Operation, nil] nil for a parameter
      def definition(value) = @definitions[value.id]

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

      # Runs the block with op names looked up in another registry.
      #
      # @param registry [Registry]
      # @return [Object] the block's value
      # @private
      def with_registry(registry)
        saved = @registry
        @registry = registry
        yield
      ensure
        @registry = saved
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

      def decomposition(op, operands, attrs, result_types)
        result = IR.decompose_with(self, op, operands, attrs)
        results = result.is_a?(Array) ? result : [result]
        unless results.all?(Value) && results.map(&:type) == result_types
          raise Error, "the decomposition of #{op.name} gives #{results.map { |r| r.respond_to?(:type) ? r.type : r }.join(", ")}, " \
            "but #{op.name} gives #{result_types.join(", ")}"
        end

        result
      end

      def new_value(type)
        value = Value.new(id: @types.size, type: type)
        @types[value.id] = type
        value
      end
    end
  end
end
