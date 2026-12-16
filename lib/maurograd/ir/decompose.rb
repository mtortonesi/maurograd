module Maurograd
  module IR
    class << self
      # A copy of a function where ops are replaced by their decomposition,
      # recursively.
      #
      #   IR.decompose(f)                        # every extension op
      #   IR.decompose(f) { |op| op.name == :relu }  # only relu
      #
      # @param function [Function]
      # @yieldparam op [OpDef] an op with a decomposition
      # @yieldreturn [Boolean] whether to decompose it
      # @return [Function] the new function, verified
      def decompose(function, &predicate)
        predicate ||= ->(op) { op.trait?(:extension) }
        builder = Builder.new(decompose: predicate)
        values = {}
        function.params.each { |param| values[param.id] = builder.param(param.type) }
        function.body.each do |operation|
          result = builder.emit(operation.op, *operation.operands.map { |v| values.fetch(v.id) }, **operation.attrs)
          results = result.is_a?(Array) ? result : [result]
          operation.results.zip(results).each { |old, new| values[old.id] = new }
        end
        builder.finish(function.name, function.returns.map { |v| values.fetch(v.id) })
      end

      # Runs an op's decomposition rule on a builder, with the builder
      # looking op names up in the op's registry meanwhile.
      #
      # @param builder [Builder]
      # @param op [OpDef] with a decomposition
      # @param operands [Array<Value>]
      # @param attrs [Hash{Symbol => Object}]
      # @return [Value, Array<Value>] what the rule returns
      # @private
      def decompose_with(builder, op, operands, attrs)
        builder.with_registry(op.registry || builder.registry) do
          op.decompose_rule.call(builder, *operands, **attrs)
        end
      end
    end
  end
end
