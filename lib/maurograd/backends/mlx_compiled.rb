module Maurograd
  module Backends
    module MLX
      # An IR function lowered to MLX: its plan (IR::Executor, with the
      # function's decompositions and side data) runs inside a function
      # compiled by MLX (Maurograd::MLX.compile), so that MLX runs it as
      # one graph, fusing elementwise chains into Metal kernels. Ruby runs
      # the plan only when MLX traces the function, once (inputs keep
      # their types); later calls run MLX's compiled graph. Made by
      # Backends::MLX.compile; Trace runs its functions with it on MLX.
      #
      # Results are the plan's, bit for bit, random draws included, except
      # for pow, which MLX's compiled kernels compute with other math than
      # its precompiled ones (a few float32 ulps apart):
      # - Random draws are made before the compiled function runs, by the
      #   eager kernels, in the function's order, and passed to it as
      #   inputs: a draw depends on its shape and the backend's key
      #   (MLX.random_key) only, so these are eager mode's draws, and the
      #   key advances as in eager mode. (Inside a compiled function, MLX
      #   would bake the key in, and compute normal draws with other math.)
      # - one_hot checks its class indices on the host in eager mode,
      #   which can't happen inside a compiled function: there an index
      #   out of range gives a row of zeros. With checks on (Eager.check?,
      #   MAUROGRAD_CHECK=1), the compiled function also returns whether
      #   any index was out of range, and #run raises as eager mode does
      #   (it waits for the result to do so).
      #
      # The plan's own checks (check:) run while MLX traces it, on the
      # types of its values.
      class Compiled
        # The ops that draw random numbers.
        RANDOM_OPS = %i[random_normal random_uniform random_bernoulli].freeze

        # @return [IR::Executor] the plan run inside the compiled function
        attr_reader :executor

        # @return [Integer] how many times MLX traced the function (ran
        #   the plan in Ruby)
        attr_reader :traces

        # @param function [IR::Function]
        # @param check [Boolean] whether to check the plan's values' types
        #   (while tracing) and one_hot's class indices (at every call)
        # @raise [NotImplementedError] for an op MLX has no kernel or
        #   decomposition for
        def initialize(function, check: Eager.check?)
          @executor = IR::Executor.new(function, backend: MLX, check: check)
          @check = check
          @draws = @executor.function.body.select { |o| RANDOM_OPS.include?(o.op.name) }.map do |o|
            [o.op.name, o.op.attributes.keys.map { |key| o.attrs.fetch(key) }]
          end
          @messages = []
          @traces = 0
          @compiled = Lib.compile { |*arrays| trace(arrays) }
        end

        # @return [IR::Function] the function run (its decompositions
        #   applied)
        def function = @executor.function

        # Runs the function. Its results are MLX's lazy arrays, already
        # scheduled for computation (MLX's async eval): the GPU computes
        # them while Ruby goes on, and the graph never spans calls.
        #
        # @param args [Array<Maurograd::MLX::Array>] one per parameter
        # @return [Array<Maurograd::MLX::Array>] one per returned value
        # @raise [ArgumentError] with checks on, for one_hot class indices
        #   out of range
        def run(args)
          draws = @draws.map { |name, attrs| Kernels.public_send(name, *attrs) }
          results = @compiled.call(args + draws)
          check_flags(results.pop(@messages.size))
          Lib.async_eval(results)
          results
        end

        alias_method :call, :run

        # @return [String]
        def inspect = "#<#{self.class.name} @#{function.name}: #{function.body.size} ops, #{@draws.size} draws, traced #{@traces}>"

        private

        # The compiled function's body, which MLX runs on placeholders:
        # the plan, its random kernels taking the draws passed in,
        # collecting one_hot's flags.
        def trace(arrays)
          @traces += 1
          args = arrays.first(arrays.size - @draws.size)
          flags = []
          results = MLX.lowering(@check ? flags : true, arrays.last(@draws.size)) { @executor.run(args) }
          @messages = flags.map(&:last)
          results + flags.map(&:first)
        end

        def check_flags(flags)
          return if flags.empty?

          bad = flags.index { |flag| MLX.item(flag) != 0.0 }
          raise ArgumentError, @messages.fetch(bad) if bad
        end
      end

      class << self
        # Lowers an IR function to MLX (see Compiled).
        #
        # @param function [IR::Function]
        # @param check [Boolean] (see Compiled#initialize)
        # @return [Compiled]
        def compile(function, check: Eager.check?)
          Compiled.new(function, check: check)
        end

        # Runs the block as a function MLX is tracing (see Compiled): MLX
        # kernels that read values in eager mode don't, and random kernels
        # take, in order, the draws given. With an Array, the kernels that
        # check values push there [flag, message]: a 0-d array, nonzero
        # where the check fails, and the error to raise.
        #
        # @param flags [Array, true]
        # @param draws [Array<Maurograd::MLX::Array>]
        # @return [Object] the block's value
        def lowering(flags, draws = [])
          outer = [@lowering, @draws]
          @lowering = flags
          @draws = draws.dup
          yield
        ensure
          @lowering, @draws = outer
        end

        # Whether a function MLX is tracing is running (#lowering).
        #
        # @return [Boolean]
        def lowering? = !@lowering.nil?

        # The next draw given to #lowering, for a random kernel.
        #
        # @return [Maurograd::MLX::Array]
        # @raise [RuntimeError] if the function draws more than it was
        #   given
        def lowered_draw
          @draws.shift or raise "a lowered function drew more random numbers than were drawn for it"
        end
      end
    end
  end
end
