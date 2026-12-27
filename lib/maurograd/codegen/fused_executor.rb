module Maurograd
  module Codegen
    # An IR::Executor whose plan runs chains of elementwise ops as generated
    # kernels: the function is split into fusion groups (Partitioner), whose
    # kernels are written as C (CEmitter), compiled into one library
    # (CCompiler, cached on disk) and run in the plan where the group's ops
    # ran, each a single pass over memory. The other ops run the backend's
    # kernels, as in IR::Executor. Backends::CPU.compile makes one, and
    # Trace runs its functions with it on the CPU. CUDA::FusedExecutor runs
    # the same groups on the GPU.
    #
    # Results are the plain plan's, bit for bit (generated kernels compute
    # every op as the backend's kernels do; see CEmitter), but for the sign
    # and payload of NaNs, which C compilers don't keep. A kernel is
    # generated for its inputs' layouts as the backend's kernels leave them;
    # where a group's inputs come laid out otherwise (a transposed view
    # passed in), the group runs unfused, its ops' kernels one by one.
    #
    # With checks on, the arguments and every value the plan writes are
    # checked against their types, as IR::Executor checks them; a group's
    # intermediate values, which it never writes, aren't.
    class FusedExecutor < IR::Executor
      # @return [Partitioner] the function's fusion groups and schedule
      attr_reader :partition

      # @return [Array<Runner>] the groups' compiled kernels, by group id
      attr_reader :runners

      # @param function [IR::Function]
      # @param backend [Module] the CPU backend
      # @param check [Boolean] (see IR::Executor#initialize)
      # @param compiler [CCompiler]
      # @param emitter [CEmitter]
      # @raise [CompileError] if the kernels can't be compiled
      def initialize(function, backend: Backends::CPU, check: Eager.check?, compiler: CCompiler.default, emitter: CEmitter.new)
        @compiler = compiler
        @emitter = emitter
        super(function, backend: backend, check: check)
      end

      # @return [String] the generated kernels' C source
      def c_source = @emitter.emit(@partition.groups.map(&:kernel))

      # @return [String]
      def inspect
        fused = @partition.groups.sum { |g| g.members.size }
        "#<#{self.class.name} @#{@function.name} on #{@backend.backend_name}: #{@function.body.size} ops, #{fused} in #{@partition.groups.size} kernels, #{@paired} paired>"
      end

      private

      # The partition's steps; the groups' kernels compiled, and their
      # unfused plans added as methods g<id>(inputs).
      def steps
        @partition = Partitioner.new(@function)
        groups = @partition.groups
        @runners = groups.empty? ? [] : build(groups.map(&:kernel))
        groups.each { |g| singleton_class.class_eval(unfused(g), "(unfused k#{g.id} of @#{@function.name})", 1) }
        @partition.steps
      end

      # What runs each kernel: objects whose #call takes the arrays of its
      # inputs and gives those of its outputs, or nil if it wasn't generated
      # for their layouts. For subclasses to override.
      def build(kernels) = Runner.build(kernels, compiler: @compiler, emitter: @emitter)

      def statement(step, index, saving, using, last_use, returned)
        return super unless step.is_a?(Partitioner::Group)

        n = step.id
        targets = step.outputs.map { |v| "v#{v.id}" }.join(", ")
        "a = [#{step.inputs.map { |v| "v#{v.id}" }.join(", ")}]\n  #{targets}, = @runners[#{n}].call(a) || g#{n}(a)\n  a = nil"
      end

      # The group's ops as the backend's kernels, as a method of its inputs
      # returning its outputs.
      def unfused(group)
        every = group.operations.flat_map(&:results).to_h { |r| [r.id, true] }
        lines = ["def g#{group.id}(a)", "  k = @kernels", "  c = @constants"]
        lines << "  #{group.inputs.map { |v| "v#{v.id}" }.join(", ")}, = a" unless group.inputs.empty?
        group.operations.each { |op| lines << "  #{statement(op, nil, {}, {}, every, {})}" }
        lines << "  [#{group.outputs.map { |v| "v#{v.id}" }.join(", ")}]"
        lines << "end"
        lines.join("\n")
      end
    end
  end

  module Backends
    module CPU
      class << self
        # Compiles an IR function for the CPU (Trace runs its functions
        # with it): a Codegen::FusedExecutor, running chains of elementwise
        # ops as generated kernels, or, with MAUROGRAD_FUSE=0 or without a
        # C compiler to compile them (said once, as a warning), an
        # IR::Executor.
        #
        # @param function [IR::Function]
        # @param check [Boolean] (see IR::Executor#initialize)
        # @param compiler [Codegen::CCompiler]
        # @return [Codegen::FusedExecutor, IR::Executor]
        def compile(function, check: Eager.check?, compiler: Codegen::CCompiler.default)
          return IR::Executor.new(function, backend: self, check: check) unless fuse?

          Codegen::FusedExecutor.new(function, backend: self, check: check, compiler: compiler)
        rescue Codegen::CompileError => e
          unless @compile_warned
            @compile_warned = true
            warn "maurograd: compiled functions run unfused on the CPU: #{e.message.lines.first.chomp}"
          end
          IR::Executor.new(function, backend: self, check: check)
        end

        # Whether compiled functions fuse elementwise chains: unless
        # MAUROGRAD_FUSE=0.
        #
        # @return [Boolean]
        def fuse? = ENV.fetch("MAUROGRAD_FUSE", "1") != "0"
      end
    end
  end
end
