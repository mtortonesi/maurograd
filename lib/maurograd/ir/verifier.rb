module Maurograd
  module IR
    # Checks that a function is well-formed SSA:
    #
    # - every value is defined once, by a parameter or an operation result;
    # - every operand and returned value is defined before its use, with
    #   the type it was defined with;
    # - every operation defines at least one result;
    # - for an operation whose op is an OpDef, the op accepts the operands
    #   and attributes, the attributes are normalized, and the results have
    #   the types the op infers.
    module Verifier
      module_function

      # @param function [Function]
      # @return [Array<String>] the problems found, empty if none
      def errors(function)
        errors = []
        defined = {}
        define = lambda do |value, where|
          if defined.key?(value.id)
            errors << "#{where}: #{value} is already defined"
          else
            defined[value.id] = value.type
          end
        end
        use = lambda do |value, where|
          type = defined[value.id]
          if type.nil?
            errors << "#{where}: #{value} is used before it is defined"
          elsif type != value.type
            errors << "#{where}: #{value} has type #{value.type}, but was defined as #{type}"
          end
        end

        function.params.each { |param| define.call(param, "parameter #{param}") }
        function.body.each do |operation|
          where = "`#{Printer.operation(operation)}`"
          operation.operands.each { |operand| use.call(operand, where) }
          errors << "#{where}: defines no result" if operation.results.empty?
          errors.concat(op_errors(operation, where)) if operation.op.is_a?(OpDef)
          operation.results.each { |result| define.call(result, where) }
        end
        function.returns.each { |value| use.call(value, "return") }
        errors
      end

      # The problems the operation's op definition finds in it.
      #
      # @param operation [Operation] with an OpDef as its op
      # @param where [String] how messages name the operation
      # @return [Array<String>]
      # @private
      def op_errors(operation, where)
        op = operation.op
        types = operation.operands.map(&:type)
        attrs = op.normalize_attrs(types, operation.attrs)
        return ["#{where}: attributes should be #{Printer.attribute_dict(attrs)}"] unless attrs == operation.attrs

        expected = op.infer(types, attrs)
        actual = operation.results.map(&:type)
        return [] if expected == actual

        ["#{where}: results should have type#{"s" if expected.size > 1} #{expected.join(", ")}"]
      rescue ArgumentError => e
        ["#{where}: #{e.message}"]
      end

      # @param function [Function]
      # @return [Function] the function, if it is well-formed
      # @raise [VerificationError] listing every problem, otherwise
      def verify!(function)
        problems = errors(function)
        return function if problems.empty?

        raise VerificationError, "function @#{function.name} is malformed:\n" + problems.map { |p| "  #{p}" }.join("\n")
      end
    end
  end
end
