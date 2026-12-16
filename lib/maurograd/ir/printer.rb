module Maurograd
  module IR
    # Writes IR as text, MLIR-flavored: one operation per line, operands
    # before attributes, result types after a colon.
    #
    #   func @forward(%0: f32[32,128], %1: f32[64]) -> f32[32,64] {
    #     %2 = reduce_sum %0 {axes = [0], keepdims = false} : f32[128]
    #     return %2
    #   }
    #
    # The output is for people and for golden-file tests; there is no
    # parser yet.
    module Printer
      module_function

      # @param function [Function]
      # @return [String] the function, ending with a newline
      def function(function)
        params = function.params.map { |v| "#{v}: #{v.type}" }.join(", ")
        returns = function.returns.map(&:type)
        result_types = (returns.size == 1) ? returns.first.to_s : "(#{returns.join(", ")})"

        lines = ["func @#{function.name}(#{params}) -> #{result_types} {"]
        function.body.each { |operation| lines << "  #{operation(operation)}" }
        lines << "  return #{function.returns.join(", ")}".rstrip
        lines << "}"
        lines.join("\n") << "\n"
      end

      # @param operation [Operation]
      # @return [String] the operation, without indentation or newline
      def operation(operation)
        text = "#{operation.results.join(", ")} = #{operation.name}"
        text << " #{operation.operands.join(", ")}" unless operation.operands.empty?
        text << " #{attribute_dict(operation.attrs)}" unless operation.attrs.empty?
        text << " : #{operation.results.map(&:type).join(", ")}"
      end

      # @param attrs [Hash{Symbol => Object}]
      # @return [String] the attributes in braces, e.g. "{axes = [0], keepdims = true}"
      def attribute_dict(attrs)
        "{#{attrs.map { |key, value| "#{key} = #{attribute(value)}" }.join(", ")}}"
      end

      # @param value [Object] an attribute value
      # @return [String] the value as the printer writes it: Symbols bare
      #   (dtypes), Arrays in brackets, the rest as #inspect gives them
      def attribute(value)
        case value
        when Array then "[#{value.map { |v| attribute(v) }.join(", ")}]"
        when Symbol then value.to_s
        else value.inspect
        end
      end
    end
  end
end
