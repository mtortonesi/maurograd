module Maurograd
  module CUDA
    # Codegen::FusedExecutor on the GPU: the same fusion groups, in the same
    # order, each run as a Fusion. Results are the plain plan's, bit for
    # bit, but for the sign and payload of NaNs.
    class FusedExecutor < Codegen::FusedExecutor
      # @param function [IR::Function]
      # @param backend [Module] the CUDA backend
      # @param check [Boolean] (see IR::Executor#initialize)
      # @param compiler [Compiler]
      # @raise [CompileError] if the kernels can't be compiled
      def initialize(function, backend: Backends::CUDA, check: Eager.check?, compiler: Compiler.default)
        super
      end

      # @return [String] the generated kernels' CUDA C++ source, each once
      def c_source
        @partition.groups.filter_map { |g| Fusion.plan(g.kernel) }.flat_map { |p| p.launches.map(&:source) }.grep(String).uniq.join("\n")
      end

      private

      # A group left without a Fusion declines every call: its ops run one
      # by one.
      def build(kernels) = Fusion.build(kernels, compiler: @compiler).map { |f| f || ->(_arrays) {} }
    end
  end
end
