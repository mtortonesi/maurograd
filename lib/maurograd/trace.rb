require_relative "eager"

module Maurograd
  # Raised for what can't happen while tracing: reading a traced tensor's
  # values (item, to_host), seeding, tracing inside a trace, or using a
  # traced value after its trace.
  class TraceError < StandardError; end

  # A trace: Ruby code on Tensors run once to record the IR ops it runs,
  # instead of running them, into an IR function.
  #
  #   trace = Maurograd::Trace.capture(x, state: [model, optimizer]) do |x|
  #     optimizer.zero_grad
  #     loss = Maurograd::Losses::MSE.apply(model.call(x), target)
  #     loss.backward
  #     optimizer.step
  #     loss
  #   end
  #   trace.function   # the IR function: inputs -> outputs, new state
  #   trace.call(x2)   # runs it, writing the new state back
  #
  # Tracing is a backend: while the block runs, the arguments and the
  # state are Tensors of the trace's backend (Trace::Backend), whose arrays
  # (Trace::Array) are values of the function being built and whose kernel
  # table emits each op instead of computing it. So Tensor methods, layers,
  # losses, autograd (backward is traced as ops too) and the optimizers'
  # update functions trace as they are. The trace's backend is also the
  # default backend inside the block, so tensors made there without a
  # backend (Maurograd.randn(...), Tensor.new(array)) belong to the trace.
  #
  # The function's inputs are, in order of first use:
  # - the arguments (Tensors, or host data converted to the target backend);
  # - the state: the data and gradients of the state's tensors (the
  #   parameters of a Layers::Module, Optim::Optimizer or Optim::EMA given
  #   as state, or Tensors themselves), the modules' buffers, and the
  #   optimizers' state arrays (momentum, moment estimates, averages);
  # - the hyperparameters of the optimizers' steps (the learning rate,
  #   Adam's bias-corrected step size), which #call computes again at
  #   every call, running the optimizers' Ruby part (Adam counts its
  #   steps; see Optim::Compilable);
  # - Tensors of another backend the block uses (closed over, made outside
  #   the trace), read again at every call;
  # - native arrays the block uses (host data turned into a Tensor during
  #   the trace): constants, with their values at the time of the trace.
  #
  # Its results are the block's Tensors (the block may return Tensors,
  # native arrays, numbers, nil, or Arrays and Hashes of them: #call gives
  # the same structure, native arrays of the target backend for the
  # traced ones), then the state the block
  # changed: tensors' data and gradients, buffers, optimizers' state
  # arrays. The state itself is
  # left as it was: tracing records the code, #call runs it.
  #
  # Ruby values the block reads (numbers, flags, shapes, its control flow)
  # are part of the trace, not inputs. Reading a traced tensor's values
  # raises TraceError.
  class Trace
    # Where an input of the function comes from at each call.
    #
    # kind is :argument (source: the argument's index), :data or :grad (a
    # state Tensor's), :buffer (source: [module, instance variable name]),
    # :slot (an optimizer's state array: [optimizer, instance variable
    # name, index]), :hyper (a hyperparameter of a step: [step, name,
    # dtype], see #hyperparameters), :tensor (a Tensor of another backend,
    # read by reference) or :array (a native array of the target backend:
    # a constant).
    Input = Struct.new(:kind, :source, :type)

    # A piece of state the function changes, written back by #call: kind
    # is :data, :grad, :buffer or :slot (target as in Input); index is the
    # result's position among the function's results, or nil to set it to
    # nil (a gradient cleared).
    Update = Struct.new(:kind, :target, :index)

    # Where Trace.current keeps the trace being recorded (per thread).
    THREAD_KEY = :maurograd_trace

    class << self
      # The trace being recorded on this thread, if any.
      #
      # @return [Trace, nil]
      def current = Thread.current[THREAD_KEY]

      # Records a trace of the block.
      #
      # @param args [Array<Tensor, host data>] passed to the block as
      #   Tensors of the trace
      # @param state [Array<Layers::Module, Optim::Optimizer, Optim::EMA, Tensor>] what
      #   the block may read and change besides its arguments
      # @param backend [Symbol, Module, nil] where #call runs the function;
      #   by default the backend of the tensor arguments and state, or
      #   Maurograd.backend
      # @param name [Symbol] the function's name
      # @yieldparam tensors [Tensor] the arguments, as traced Tensors
      # @yieldreturn [Tensor, Array, Hash, Numeric, nil] the outputs
      # @return [Trace] the finished trace
      # @raise [TraceError] for what can't be traced (see TraceError)
      # @raise [ArgumentError] for arguments or state of the wrong kind, or
      #   on another backend
      def capture(*args, state: [], backend: nil, name: :traced, &block)
        raise ArgumentError, "Trace.capture needs a block" unless block

        trace = new(Trace.target_backend(args, state, backend))
        trace.__send__(:record, args, state, name, &block)
        trace
      end

      # The emitter of the trace being recorded, if one of the operands
      # belongs to it: for an op that mixes traced Tensors with others,
      # which runs in the trace (see Eager::Emitter#emit).
      #
      # @param operands [Array<Object>]
      # @return [Trace::Emitter, nil]
      # @private
      def emitter_for(operands)
        trace = current
        return nil unless trace

        backend = trace.backend
        (operands.any? { |t| t.is_a?(Tensor) && t.backend.equal?(backend) }) ? trace.emitter : nil
      end

      # @private
      def target_backend(args, state, backend)
        return Backends.fetch(backend) if backend

        tensors = args.grep(Tensor) + state_tensors(state)
        tensors.first&.backend || Maurograd.backend
      end

      # The tensors of the state objects (parameters), each once.
      #
      # @private
      def state_tensors(state)
        seen = {}.compare_by_identity
        state.each do |object|
          tensors = case object
          when Tensor then [object]
          when Layers::Module, Optim::Compilable then object.params_for_trace
          else raise ArgumentError, "state must be Layers::Modules, Optim::Optimizers, Optim::EMAs or Tensors, got #{object.class}"
          end
          tensors.each { |t| seen[t] = true }
        end
        seen.keys
      end
    end

    # @return [IR::Function] the traced function (nil until recorded)
    attr_reader :function

    # @return [Array<Input>] where each of the function's parameters comes from
    attr_reader :inputs

    # @return [Array<Update>] the state the function changes
    attr_reader :updates

    # @return [Module] the backend #call runs the function on
    attr_reader :target

    # @return [Trace::Backend] the backend of the trace's Tensors
    attr_reader :backend

    # @return [Trace::Emitter] the op emitter of the trace's Tensors
    attr_reader :emitter

    # @return [IR::Builder] where the ops are recorded
    # @private
    attr_reader :builder

    # @param target [Module] where the function will run
    def initialize(target)
      @target = target
      @builder = IR::Builder.new
      @backend = Trace::Backend.new(self)
      @emitter = Trace::Emitter.new(self)
      @inputs = []
      @updates = []
      @lifted_arrays = {}.compare_by_identity
      @lifted_tensors = {}.compare_by_identity
      @stateful = []
      @steps = []
      @hyper_inputs = {}
      @open = false
      @function = nil
      @initial_grads_read = false
    end

    # Whether the trace is being recorded.
    #
    # @return [Boolean]
    def open? = @open

    # Whether the traced code read a state tensor's gradient, nil or not,
    # before replacing it (as optimizer.zero_grad does): if it didn't, the
    # function computes the same whatever the gradients are when it's
    # called, and so serves calls with or without them (Compiled).
    #
    # @return [Boolean]
    def initial_grads_read? = @initial_grads_read

    # Records that the code read a state tensor's gradient before
    # replacing it (Tensor#grad, backward).
    #
    # @return [void]
    # @private
    def initial_grad_read
      @initial_grads_read = true
    end

    # Runs the function on the target backend: the arguments and the
    # state's current values in, the outputs out (Tensors that don't
    # require grad, in the block's structure), the changed state written
    # back.
    #
    # @param args [Array<Tensor, host data>] of the types they had when traced
    # @return [Tensor, Array, Hash, Numeric, nil] the outputs
    # @raise [ArgumentError] for arguments or state of other types than when traced
    def call(*args)
      raise ArgumentError, "the trace takes #{@arg_count} arguments, got #{args.size}" unless args.size == @arg_count

      run(bind_inputs(args) { |problem| raise ArgumentError, problem })
    end

    # The function's input values for a call with these arguments: the
    # arguments, then the state's current arrays. Where an input has
    # another type than when traced (or a state array is gone), yields a
    # description of the problem, and returns the block's value.
    #
    # Then, for the optimizers' steps the function takes, runs their Ruby
    # part (Optim::Compilable#step_hyperparameters: Adam counts the step)
    # once per step, in order, for the hyperparameter inputs. Where a
    # hyperparameter became zero, or stopped being zero, which changes the
    # update's ops, puts the optimizers' Ruby state back and yields.
    #
    # @param args [Array<Tensor, host data, native array>]
    # @yieldparam problem [String]
    # @return [Array<native array>, Object]
    # @private
    def bind_inputs(args)
      values = ::Array.new(@inputs.size)
      i = 0
      while i < @inputs.size
        input = @inputs[i]
        unless input.kind == :hyper
          value, problem = bind(input, args)
          problem ||= IR::Interpreter.mismatch(@target, input.type, value)&.then { |p| "#{describe(input)} #{p}" }
          return yield(problem) if problem

          values[i] = value
        end
        i += 1
      end
      return values if @steps.empty?

      hypers, problem = step_hyperparameters
      return yield(problem) if problem

      kernels = @target.ir_kernels
      @inputs.each_with_index do |input, k|
        next unless input.kind == :hyper

        step, name, dtype = input.source
        values[k] = kernels.constant(hypers[step][name].to_f, dtype)
      end
      values
    end

    # Runs the function on input values from #bind_inputs: writes the
    # changed state back and returns the outputs.
    #
    # @param values [Array<native array>]
    # @return [Tensor, Array, Hash, Numeric, nil]
    # @private
    def run(values)
      results = executor.run(values)
      @updates.each { |update| write(update, update.index && results[update.index]) }
      rebuild(@structure, results)
    end

    # The function optimized for the target backend
    # (IR::Passes.optimize), made once.
    #
    # @return [IR::Function]
    def optimized
      @optimized ||= IR::Passes.optimize(@function, backend: @target)
    end

    # The plan #call runs the function with, made on the first call: the
    # #optimized function's, lowered by the target backend where it
    # compiles functions (Backends::MLX.compile), an IR::Executor
    # otherwise.
    #
    # @return [IR::Executor, Backends::MLX::Compiled]
    def executor
      @executor ||= @target.respond_to?(:compile) ? @target.compile(optimized) : IR::Executor.new(optimized, backend: @target)
    end

    # The function, in the IR's text form.
    #
    # @return [String]
    def to_s = @function.to_s

    # @return [String]
    def inspect = "#<#{self.class.name} @#{@function&.name} on #{@target.backend_name}: #{@inputs.size} inputs, #{@updates.size} updates>"

    # A traced array wrapping a new value of the function.
    #
    # @param value [IR::Value]
    # @return [Trace::Array]
    # @private
    def wrap(value) = Trace::Array.new(value, self)

    # Emits an op from the kernel table (the trace backend's "kernels").
    #
    # @private
    def emit_kernel(op, operands, attrs)
      result = @builder.emit(op, *operands.map { |x| value_of(x) }, **attrs)
      result.is_a?(::Array) ? result.map { |v| wrap(v) } : wrap(result)
    end

    # The function's value for an array the trace's code handed over: a
    # traced array of this trace, or a native array of a real backend,
    # lifted as a constant input.
    #
    # @private
    def value_of(x)
      return x.value if x.is_a?(Trace::Array) && x.trace.equal?(self) && @open
      raise TraceError, "a traced value used outside its trace" if x.is_a?(Trace::Array)

      lift_array(x).value
    end

    # A scalar constant of a dtype, as a traced array.
    #
    # @private
    def constant(value, dtype)
      raise TraceError, "a traced value used outside its trace" unless @open
      raise ArgumentError, "expected a number, got #{value.inspect}" unless value.is_a?(Numeric)

      value = (dtype == :i32) ? value : value.to_f
      wrap(@builder.constant(value: value, dtype: dtype))
    end

    # A native array of a real backend (or host data), as a constant input
    # (each array once).
    #
    # @private
    def lift_array(x)
      raise TraceError, "a traced value used outside its trace" unless @open

      @lifted_arrays[x] ||= begin
        array = @target.native?(x) ? x : @target.from(x)
        new_input(:array, array, IR::Type.intern(array.shape, @target.ir_dtype(array)))
      end
    end

    # A Tensor of another backend, as a Tensor of the trace whose data is
    # read from it at every call (each Tensor once). It requires grad if
    # the Tensor does: backward reaching it raises (see #record).
    #
    # @private
    def lift_tensor(tensor)
      raise TraceError, "a traced value used outside its trace" unless @open

      @lifted_tensors[tensor] ||= begin
        array = new_input(:tensor, tensor, tensor.type)
        Tensor.new(array, requires_grad: tensor.requires_grad, backend: @backend)
      end
    end

    # The hyperparameters of a step of an optimizer (or EMA) that is state
    # of the trace, as the step's code will use them: zeros stay numbers,
    # the others become Trace::Hyperparameters, inputs of the function. At
    # every call, #bind_inputs runs the optimizer's Ruby part again
    # (Optim::Compilable#step_hyperparameters), once per step recorded, in
    # order, and passes the numbers in.
    #
    # @param object [Optim::Compilable]
    # @param hypers [Hash{Symbol => Numeric}]
    # @return [Hash{Symbol => Numeric, Trace::Hyperparameter}]
    # @raise [TraceError] for an optimizer that isn't state of the trace
    # @private
    def hyperparameters(object, hypers)
      raise TraceError, "a traced value used outside its trace" unless @open
      unless @stateful.any? { |o| o.equal?(object) }
        raise TraceError, "#{object.class} steps in traced code but isn't its state: give it as state (Maurograd.compile(model, optimizer) { ... })"
      end

      step = @steps.size
      @steps << [object, hypers.select { |_, x| x.zero? }.keys]
      hypers.to_h { |name, x| [name, x.zero? ? x : Hyperparameter.new(self, step, name)] }
    end

    # The input of the function for a hyperparameter of a step, as a
    # scalar Tensor of a dtype (each once).
    #
    # @private
    def hyper_input(step, name, dtype)
      raise TraceError, "a traced value used outside its trace" unless @open

      @hyper_inputs[[step, name, dtype]] ||= Tensor.wrap(new_input(:hyper, [step, name, dtype], IR::Type.intern([], dtype)), @backend)
    end

    private

    def new_input(kind, source, type)
      @inputs << Input.new(kind, source, type)
      wrap(@builder.param(type))
    end

    def record(args, state, name)
      raise TraceError, "already tracing: traces don't nest" if Trace.current

      tensors = Trace.state_tensors(state)
      tensors.each do |t|
        raise ArgumentError, "state on #{t.backend.backend_name}, the trace runs on #{@target.backend_name}" unless t.backend.equal?(@target)
      end
      modules = state.grep(Layers::Module).flat_map(&:modules).uniq(&:object_id)
      @stateful = state.grep(Optim::Compilable).uniq(&:object_id)
      default = Maurograd.backend
      saved_tensors = []
      saved_buffers = []
      saved_optimizers = @stateful.map { |o| [o, o.trace_snapshot] }
      Thread.current[THREAD_KEY] = self
      Maurograd.instance_variable_set(:@backend, @backend)
      @open = true
      begin
        traced_args = args.each_with_index.map { |arg, i| traced_argument(arg, i) }
        @arg_count = args.size
        state_inputs = tensors.map do |t|
          data = new_input(:data, t, t.type)
          grad = t.grad && new_input(:grad, t, IR::Type.intern(t.grad.shape, @target.ir_dtype(t.grad)))
          saved_tensors << [t, t.swap_for_trace(data, @backend, grad, self)]
          [t, data, grad]
        end
        buffer_inputs = modules.flat_map do |m|
          m.class.buffer_names.filter_map do |buffer|
            ivar = :"@#{buffer}"
            value = m.instance_variable_get(ivar)
            next unless value

            traced = new_input(:buffer, [m, ivar], IR::Type.intern(value.shape, @target.ir_dtype(value)))
            saved_buffers << [m, ivar, value]
            m.instance_variable_set(ivar, traced)
            [m, ivar, traced]
          end
        end

        slot_inputs = @stateful.flat_map do |o|
          o.trace_array_names.filter_map do |ivar|
            arrays = o.instance_variable_get(ivar)
            next unless arrays.is_a?(::Array)

            traced = arrays.each_with_index.map do |a, i|
              a && new_input(:slot, [o, ivar, i], IR::Type.intern(a.shape, @target.ir_dtype(a)))
            end
            o.instance_variable_set(ivar, traced.dup)
            [o, ivar, traced]
          end
        end

        result = yield(*traced_args)
        saved_tensors.each { |t, _| t.unwatch_grad }
        unreached = @lifted_tensors.values.select(&:grad)
        unless unreached.empty?
          raise TraceError, "backward reached #{unreached.size} tensor(s) that are not state of the trace: " \
            "give their modules or optimizers as state"
        end
        returns = []
        @structure = structure(result, returns)
        state_updates(state_inputs, buffer_inputs, slot_inputs, returns)
        @function = @builder.finish(name, returns)
      ensure
        @open = false
        saved_tensors.each { |t, previous| t.swap_for_trace(*previous) }
        saved_buffers.each { |m, ivar, value| m.instance_variable_set(ivar, value) }
        saved_optimizers.each { |o, snapshot| o.trace_restore(snapshot) }
        Maurograd.instance_variable_set(:@backend, default)
        Thread.current[THREAD_KEY] = nil
      end
    end

    def traced_argument(arg, index)
      raise ArgumentError, "argument #{index}: expected a Tensor or host data, got #{arg.class}" if arg.is_a?(Trace::Array)

      array = Tensor.to_native(arg, @target)
      Tensor.wrap(new_input(:argument, index, IR::Type.intern(array.shape, @target.ir_dtype(array))), @backend)
    end

    # The block's result with its Tensors replaced by their positions in
    # returns (appended), for #rebuild.
    def structure(result, returns)
      case result
      when Tensor
        tensor = result.backend.equal?(@backend) ? result : lift_tensor(result)
        returns << value_of(tensor.data)
        [:tensor, returns.size - 1]
      when Trace::Array
        returns << value_of(result)
        [:native, returns.size - 1]
      when ::Array then [:array, result.map { |r| structure(r, returns) }]
      when Hash then [:hash, result.transform_values { |r| structure(r, returns) }]
      when Numeric, String, Symbol, true, false, nil then [:literal, result]
      else raise TraceError, "a trace can return Tensors, native arrays, numbers, nil, and Arrays and Hashes of them, got #{result.class}"
      end
    end

    def rebuild(structure, results)
      kind, content = structure
      case kind
      when :tensor then Tensor.wrap(results[content], @target)
      when :native then results[content]
      when :array then content.map { |s| rebuild(s, results) }
      when :hash then content.transform_values { |s| rebuild(s, results) }
      else content
      end
    end

    def state_updates(state_inputs, buffer_inputs, slot_inputs, returns)
      state_inputs.each do |t, data, grad|
        changed(:data, t, data, t.data, returns)
        changed(:grad, t, grad, t.grad, returns)
      end
      buffer_inputs.each do |m, ivar, traced|
        changed(:buffer, [m, ivar], traced, m.instance_variable_get(ivar), returns)
      end
      slot_inputs.each do |o, ivar, traced|
        final = o.instance_variable_get(ivar)
        traced.each_index { |i| changed(:slot, [o, ivar, i], traced[i], final[i], returns) }
      end
    end

    def changed(kind, target, before, after, returns)
      return if after.equal?(before)

      if after.nil?
        @updates << Update.new(kind, target, nil)
      else
        returns << value_of(after)
        @updates << Update.new(kind, target, returns.size - 1)
      end
    end

    # The input's value for a call, and a problem if it can't have one.
    def bind(input, args)
      case input.kind
      when :argument then [Tensor.to_native(args[input.source], @target)]
      when :data then state_array(input.source, input.source.data, "data")
      when :grad then state_array(input.source, input.source.grad, "gradient")
      when :buffer then [input.source[0].instance_variable_get(input.source[1])]
      when :slot then slot(*input.source)
      when :tensor then state_array(input.source, input.source.data, "data")
      else [input.source]
      end
    end

    def describe(input)
      case input.kind
      when :argument then "argument #{input.source}"
      when :data, :tensor then "a traced tensor's data"
      when :grad then "a traced tensor's gradient"
      when :buffer then "buffer #{input.source[1]} of #{input.source[0].class}"
      when :slot then "#{input.source[1]}[#{input.source[2]}] of #{input.source[0].class}"
      when :hyper then "hyperparameter #{input.source[1]}"
      else "a constant"
      end
    end

    def state_array(tensor, array, what)
      return [nil, "a traced tensor is now on #{tensor.backend.backend_name}, not #{@target.backend_name}"] unless tensor.backend.equal?(@target)
      return [nil, "a traced tensor's #{what} is nil now"] if array.nil?

      [array]
    end

    # The numbers of each step the function takes (see #bind_inputs), or
    # a problem, with the optimizers' Ruby state put back.
    def step_hyperparameters
      snapshots = @stateful.map(&:trace_snapshot)
      hypers = @steps.map do |object, zeros|
        numbers = object.step_hyperparameters
        now = numbers.select { |_, x| x.zero? }.keys
        next numbers if now == zeros

        @stateful.zip(snapshots).each { |o, snapshot| o.trace_restore(snapshot) }
        return [nil, "#{object.class}'s zero hyperparameters changed (#{zeros.inspect} when traced, #{now.inspect} now)"]
      end
      [hypers]
    end

    def slot(object, ivar, index)
      array = object.instance_variable_get(ivar)[index]
      array ? [array] : [nil, "#{ivar}[#{index}] of #{object.class} is nil now"]
    end

    def write(update, array)
      case update.kind
      when :data then update.target.data = array
      when :grad then update.target.grad = array
      when :slot then update.target[0].instance_variable_get(update.target[1])[update.target[2]] = array
      else update.target[0].instance_variable_set(update.target[1], array)
      end
    end

    # A hyperparameter of an optimizer's step while tracing (see
    # Trace#hyperparameters): an input of the function, which the update
    # functions take as a scalar Tensor of their dtype.
    class Hyperparameter
      # @return [Symbol] e.g. :lr
      attr_reader :name

      # @param trace [Trace]
      # @param step [Integer] the step's position among the trace's steps
      # @param name [Symbol]
      def initialize(trace, step, name)
        @trace = trace
        @step = step
        @name = name
      end

      # @param dtype [Symbol] :f32 or :f64
      # @return [Tensor] the input, a 0-d traced Tensor
      def tensor(dtype) = @trace.hyper_input(@step, @name, dtype)

      # @return [String]
      def inspect = "#<#{self.class.name} #{@name} of step #{@step}>"
    end

    # The native array of a trace: a value of the function being built,
    # with the operators layers use on native arrays (buffers' running
    # statistics, gradient accumulation), which emit ops.
    class Array
      # @return [IR::Value]
      attr_reader :value

      # @return [Trace]
      attr_reader :trace

      # @param value [IR::Value]
      # @param trace [Trace]
      def initialize(value, trace)
        @value = value
        @trace = trace
      end

      # @return [::Array<Integer>]
      def shape = @value.type.shape

      # @return [Integer]
      def ndim = shape.size

      # @return [Integer] the number of elements
      def size = shape.reduce(1, :*)

      # @return [Symbol] :f32, :f64 or :i32
      def dtype = @value.type.dtype

      # @param other [Trace::Array, Numeric, native array]
      # @return [Trace::Array]
      def +(other) = binary(:add, other)

      # @param other [Trace::Array, Numeric, native array]
      # @return [Trace::Array]
      def -(other) = binary(:sub, other)

      # @param other [Trace::Array, Numeric, native array]
      # @return [Trace::Array]
      def *(other) = binary(:mul, other)

      # @param other [Trace::Array, Numeric, native array]
      # @return [Trace::Array]
      def /(other) = binary(:div, other)

      # @param other [Numeric] a constant exponent
      # @return [Trace::Array]
      # @raise [TraceError] for a traced exponent
      def **(other)
        raise TraceError, "a traced exponent: ** takes a number" unless other.is_a?(Numeric)

        @trace.emit_kernel(IR.registry.fetch(:pow), [self], {exponent: other})
      end

      # @return [Trace::Array]
      def -@ = @trace.emit_kernel(IR.registry.fetch(:neg), [self], {})

      # Lets a number come first: 2.0 - array.
      #
      # @param other [Numeric]
      # @return [Array(Trace::Array, Trace::Array)]
      def coerce(other) = [@trace.constant(other, dtype), self]

      # @return [String] e.g. "#<Maurograd::Trace::Array f32[2,3] %4>"
      def inspect = "#<#{self.class.name} #{@value.type} %#{@value.id}>"

      private

      def binary(name, other)
        other = @trace.constant(other, dtype) if other.is_a?(Numeric)
        @trace.emit_kernel(IR.registry.fetch(name), [self, other], {})
      end
    end

    # The kernel table of a trace's backend: one method per op of
    # IR.registry, which emits the op (operands, then the attributes
    # positionally, as kernels take them).
    #
    # Where the target backend has no kernel for an op, its method raises
    # NotImplementedError, as a missing kernel makes the eager emitter
    # run the op's decomposition: the trace then records the
    # decomposition, as eager runs it on that backend (and differentiates
    # through it).
    class Kernels
      # @param trace [Trace]
      def initialize(trace)
        @trace = trace
        @target_kernels = trace.target.ir_kernels
      end

      IR.registry.each do |op|
        keys = op.attributes.keys
        name = op.name
        define_method(name) do |*args|
          raise NotImplementedError, "#{@trace.target.backend_name} has no kernel for #{name}" unless @target_kernels.respond_to?(name)

          if op.variadic?
            operands = args.first
            values = args.drop(1)
          else
            operands = args.first(args.size - keys.size)
            values = args.last(keys.size)
          end
          @trace.emit_kernel(op, operands, keys.zip(values).to_h)
        end
      end
    end

    # The backend of a trace's Tensors: its native arrays are
    # Trace::Arrays, its kernels emit ops, and reading values raises.
    class Backend < ::Module
      # @return [Trace]
      attr_reader :trace

      # @return [Trace::Kernels]
      attr_reader :ir_kernels

      # @param trace [Trace]
      def initialize(trace)
        super()
        @trace = trace
        @ir_kernels = Trace::Kernels.new(trace)
      end

      # @return [Symbol] :trace
      def backend_name = :trace

      # @return [String]
      def inspect = "#<Maurograd::Trace::Backend for #{@trace.target.backend_name}>"

      alias_method :to_s, :inspect

      # @param x [Object]
      # @return [Boolean] whether x is an array of this trace
      def native?(x) = x.is_a?(Trace::Array) && x.trace.equal?(@trace)

      # @param x [Trace::Array]
      # @return [Symbol]
      def ir_dtype(x) = x.dtype

      # An array of the trace: a traced array as it is; host data or
      # another backend's array as a constant input of the function.
      #
      # @param x [Trace::Array, host data, native array]
      # @return [Trace::Array]
      # @raise [TraceError] for an array of another trace, or after the trace
      def from(x)
        return x if native?(x)
        raise TraceError, "a traced value used outside its trace" if x.is_a?(Trace::Array)

        @trace.lift_array(x)
      end

      # @param shape [::Array<Integer>]
      # @return [Trace::Array] float32 zeros
      def zeros(shape) = filled(shape, 0.0)

      # @param shape [::Array<Integer>]
      # @return [Trace::Array] float32 ones
      def ones(shape) = filled(shape, 1.0)

      # @param shape [::Array<Integer>]
      # @return [Trace::Array] float32 N(0, 1) draws
      def normal(shape) = @ir_kernels.random_normal(shape, :f32)

      # @param shape [::Array<Integer>]
      # @return [Trace::Array] float32 U[0, 1) draws
      def uniform(shape) = @ir_kernels.random_uniform(shape, :f32)

      # @param shape [::Array<Integer>]
      # @param keep_prob [Numeric]
      # @return [Trace::Array] float32 1s with probability keep_prob, else 0s
      def bernoulli(shape, keep_prob) = @ir_kernels.random_bernoulli(shape, keep_prob, :f32)

      # @param x [Trace::Array]
      # @param shape [::Array<Integer>]
      # @return [Trace::Array]
      def reshape(x, *shape) = @ir_kernels.reshape(x, shape)

      # @param x [Trace::Array]
      # @param axes [::Array<Integer>]
      # @return [Trace::Array]
      def transpose(x, *axes) = @ir_kernels.transpose(x, axes)

      # @param x [Trace::Array]
      # @param axis [Integer]
      # @param start [Integer]
      # @param stop [Integer]
      # @return [Trace::Array]
      def slice(x, axis, start, stop) = @ir_kernels.slice(x, axis, start, stop)

      # @param x [Trace::Array]
      # @param axis [Integer]
      # @param before [Integer]
      # @param after [Integer]
      # @return [Trace::Array]
      def pad(x, axis, before, after) = @ir_kernels.pad(x, axis, before, after)

      # @param arrays [::Array<Trace::Array>]
      # @param axis [Integer]
      # @return [Trace::Array]
      def concat(arrays, axis) = @ir_kernels.concat(arrays, axis)

      # The sum over all elements or the given axes (see Backends::CPU.sum).
      #
      # @param x [Trace::Array]
      # @param axis [Integer, ::Array<Integer>, nil]
      # @param keepdims [Boolean]
      # @return [Trace::Array]
      def sum(x, axis: nil, keepdims: false) = @ir_kernels.reduce_sum(float(x), axis.nil? ? nil : Array(axis), keepdims)

      # The mean over all elements or the given axes (see Backends::CPU.mean).
      #
      # @param x [Trace::Array]
      # @param axis [Integer, ::Array<Integer>, nil]
      # @param keepdims [Boolean]
      # @return [Trace::Array]
      def mean(x, axis: nil, keepdims: false)
        axes = axis.nil? ? (0...x.ndim).to_a : Array(axis)
        sum(x, axis: axes, keepdims: keepdims) / axes.reduce(1) { |n, a| n * x.shape[a] }
      end

      # The maximum over all elements or the given axes (see Backends::CPU.max).
      #
      # @param x [Trace::Array]
      # @param axis [Integer, ::Array<Integer>, nil]
      # @param keepdims [Boolean]
      # @return [Trace::Array]
      def max(x, axis: nil, keepdims: false) = @ir_kernels.reduce_max(float(x), axis.nil? ? nil : Array(axis), keepdims)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def exp(x) = @ir_kernels.exp(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def log(x) = @ir_kernels.log(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def sqrt(x) = @ir_kernels.sqrt(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def log1p(x) = @ir_kernels.log1p(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def sin(x) = @ir_kernels.sin(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def cos(x) = @ir_kernels.cos(x)

      # @param x [Trace::Array]
      # @return [Trace::Array]
      def abs(x) = @ir_kernels.abs(x)

      # @param a [Trace::Array]
      # @param b [Trace::Array, Numeric]
      # @return [Trace::Array]
      def maximum(a, b) = @ir_kernels.maximum(a, operand(b, a))

      # @param a [Trace::Array]
      # @param b [Trace::Array, Numeric]
      # @return [Trace::Array]
      def minimum(a, b) = @ir_kernels.minimum(a, operand(b, a))

      # @param a [Trace::Array]
      # @param b [Trace::Array, Numeric]
      # @return [Trace::Array] float 1s where a > b, 0s elsewhere
      def greater(a, b) = float(@ir_kernels.greater(a, operand(b, a)))

      # @param a [Trace::Array]
      # @param b [Trace::Array, Numeric]
      # @return [Trace::Array] float 1s where a >= b, 0s elsewhere
      def greater_equal(a, b) = float(@ir_kernels.greater_equal(a, operand(b, a)))

      # @param a [Trace::Array]
      # @param b [Trace::Array]
      # @return [Trace::Array]
      def matmul(a, b) = @ir_kernels.matmul(a, b, false, false)

      # @param a [Trace::Array]
      # @param b [Trace::Array]
      # @return [Trace::Array]
      def solve(a, b) = @ir_kernels.solve(a, b)

      # @param a [Trace::Array]
      # @return [Trace::Array]
      def inv(a) = @ir_kernels.inv(a)

      # @param a [Trace::Array]
      # @return [Trace::Array]
      def logdet(a) = @ir_kernels.logdet(a)

      # @param indices [Trace::Array, ::Array<Integer>]
      # @param num_classes [Integer]
      # @return [Trace::Array] float32 one-hot rows
      def one_hot(indices, num_classes)
        indices = native?(indices) ? @ir_kernels.cast(indices, :i32) : from(Maurograd::CPU.array(indices, :i32))
        @ir_kernels.one_hot(indices, num_classes, :f32)
      end

      # @param _x [Trace::Array]
      # @return [void]
      # @raise [TraceError] always: checking values needs them
      def all_finite?(_x) = no_values("all_finite?")

      # Nothing to wait for while tracing.
      #
      # @param _arrays [::Array<Trace::Array, nil>]
      # @return [nil]
      def eval(_arrays) = nil

      # Nothing to start while tracing.
      #
      # @param _arrays [::Array<Trace::Array, nil>]
      # @return [nil]
      def eval_async(_arrays) = nil

      # @param _x [Trace::Array]
      # @return [void]
      # @raise [TraceError] always: traced values have no values yet
      def to_host(_x) = no_values("to_host")

      # @param _x [Trace::Array]
      # @return [void]
      # @raise [TraceError] always
      def to_numo(_x) = no_values("to_numo")

      # @param _x [Trace::Array]
      # @return [void]
      # @raise [TraceError] always
      def item(_x) = no_values("item")

      # @param _n [Integer]
      # @return [void]
      # @raise [TraceError] always
      def seed(_n) = raise(TraceError, "Maurograd.seed! inside a trace: seed before running the traced code")

      private

      def float(x) = (x.dtype == :i32) ? @ir_kernels.cast(x, :f32) : x

      def operand(b, like) = b.is_a?(Numeric) ? @trace.constant(b, like.dtype) : b

      def filled(shape, value)
        @ir_kernels.broadcast_to(@trace.constant(value, :f32), shape)
      end

      def no_values(call)
        raise TraceError, "#{call} of a traced tensor: values don't exist while tracing; " \
          "read them outside the traced code, from its results"
      end
    end

    # The op emitter of a trace's Tensors: Eager::Emitter on the trace's
    # backend, which also takes Tensors of other backends, lifting them
    # into the trace (Trace#lift_tensor).
    class Emitter < Eager::Emitter
      # @param trace [Trace]
      def initialize(trace)
        @trace = trace
        super(trace.backend)
      end

      # (see Eager::Emitter#emit)
      def emit(op, *operands, **attrs)
        i = 0
        while i < operands.size
          t = operands[i]
          operands[i] = @trace.lift_tensor(t) if t.is_a?(Tensor) && !t.backend.equal?(backend)
          i += 1
        end
        super
      end
    end
  end
end
