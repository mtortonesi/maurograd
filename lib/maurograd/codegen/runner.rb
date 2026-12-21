module Maurograd
  module Codegen
    # A compiled kernel, ready to run on CPU arrays laid out as the kernel
    # was generated for (it checks them, in C: Maurograd::CPU::BoundKernel).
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
        @bound = function.bind(kernel.inputs.map { |i| [i.dtype, i.shape, i.strides] }, kernel.outputs.map { |v| [v.dtype, v.shape] }, CEmitter.scratch(kernel))
      end

      # Whether the arrays are what the kernel was generated for: dtypes,
      # shapes and layouts (strides along axes longer than 1).
      #
      # @param arrays [Array<Maurograd::CPU::Array>]
      # @return [Boolean]
      def accepts?(arrays) = @bound.accepts?(arrays)

      # Runs the kernel, if the arrays are what it was generated for
      # (#accepts?).
      #
      # @param arrays [Array<Maurograd::CPU::Array>] its inputs
      # @return [Array<Maurograd::CPU::Array>, nil] its outputs, fresh, or
      #   nil (nothing computed) for arrays it wasn't generated for
      def call(arrays) = @bound.call(arrays)

      # @return [String]
      def inspect = "#<#{self.class.name} #{@kernel.name} [#{@kernel.shape.join("x")}]: #{@kernel.inputs.size} in, #{@kernel.outputs.size} out>"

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
    end
  end
end
