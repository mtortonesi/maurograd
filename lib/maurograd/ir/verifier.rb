module Maurograd
  module IR
    # Checks that a function is well-formed SSA:
    #
    # - every value is defined once, by a parameter or an operation result;
    # - every operand and returned value is defined before its use, with
    #   the type it was defined with;
    # - every operation defines at least one result.
    #
    # Op-specific checks (operand counts, attributes, inferred result
    # types) come with the op registry.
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
          operation.results.each { |result| define.call(result, where) }
        end
        function.returns.each { |value| use.call(value, "return") }
        errors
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
