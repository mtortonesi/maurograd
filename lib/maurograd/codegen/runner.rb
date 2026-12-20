module Maurograd
  module Codegen
    # A compiled kernel, ready to run on CPU arrays laid out as the kernel
    # was generated for.
    class Runner
      # @return [Kernel]
      attr_reader :kernel

      # @return [Maurograd::CPU::Kernel]
      attr_reader :function

      # @param kernel [Kernel]
      # @param function [Maurograd::CPU::Kernel] its compiled code
      def initialize(kernel, function)
        @kernel = kernel
        @function = function
        @layouts = kernel.inputs.map { |input| [input.dtype, input.shape, significant(input.shape, input.strides)] }
        @outputs = kernel.outputs.map { |v| [v.dtype, kernel.shape] }
      end

      # Whether the arrays are what the kernel was generated for: dtypes,
      # shapes and layouts (strides along axes longer than 1).
      #
      # @param arrays [Array<Maurograd::CPU::Array>]
      # @return [Boolean]
      def accepts?(arrays)
        arrays.size == @layouts.size && arrays.each_with_index.all? do |a, i|
          dtype, shape, strides = @layouts[i]
          a.is_a?(Maurograd::CPU::Array) && a.dtype == dtype && a.shape == shape && significant(shape, a.strides) == strides
        end
      end

      # Runs the kernel.
      #
      # @param arrays [Array<Maurograd::CPU::Array>] its inputs, as
      #   #accepts? checks (the caller's duty: unchecked here)
      # @return [Array<Maurograd::CPU::Array>] its outputs, fresh
      def call(arrays) = @function.call(arrays, @outputs, EMPTY)

      # @return [String]
      def inspect = "#<#{self.class.name} #{@kernel.name} [#{@kernel.shape.join("x")}]: #{@kernel.inputs.size} in, #{@outputs.size} out>"

      # Compiles kernels (one library) and gives a Runner for each.
      #
      # @param kernels [Array<Kernel>]
      # @param compiler [CCompiler]
      # @param emitter [CEmitter]
      # @return [Array<Runner>]
      # @raise [CompileError]
      def self.build(kernels, compiler: CCompiler.default, emitter: CEmitter.new)
        library = compiler.compile(emitter.emit(kernels))
        kernels.map { |k| new(k, library.kernel(CEmitter.symbol(k))) }
      end

      EMPTY = [].freeze
      private_constant :EMPTY

      private

      def significant(shape, strides) = shape.zip(strides).map { |d, s| (d == 1) ? nil : s }
    end
  end
end
