require_relative "trace"

module Maurograd
  # A compiled function: Ruby code on Tensors, traced (Trace.capture) on
  # its first call, optimized (IR::Passes) and run as a plan
  # (IR::Executor) from then on. Made by Maurograd.compile.
  #
  # Each call looks the call's key up in a cache of traces, and traces
  # the code again on a miss. The key holds what a trace depends on that
  # Maurograd knows about:
  # - the arguments' shapes and dtypes;
  # - the backend the function runs on;
  # - whether gradients are enabled (Maurograd.no_grad);
  # - the state: which Tensors it holds (the same objects), their shapes
  #   and dtypes, whether they have a gradient and its type; the modules'
  #   training flags (train/eval) and their buffers' types; the
  #   optimizers' state arrays, each nil or its shape.
  # A trace whose code never reads the gradients the state's Tensors come
  # with (a training step that starts with optimizer.zero_grad) serves
  # calls whatever their gradients are, so that such a step is traced
  # once, not again once its first call has made the gradients.
  # A Tensor the code closes over (not state) whose type changes is traced
  # again too, and so is a step whose zero hyperparameters change (a
  # learning rate scheduled down to 0.0, for which the update leaves its
  # term out, as eager does).
  #
  # Anything else the code reads in Ruby (numbers, flags, its own control
  # flow) is baked into the trace when it's made, as JAX's jit does:
  # changing it later doesn't change what calls compute. Pass values that
  # change as arguments (a Tensor, or a number, which becomes a 0-d
  # array), or make a new Compiled. That includes random numbers:
  # Maurograd's random ops (Maurograd.randn, Maurograd.rand, dropout) draw
  # again at every call, from Maurograd's generator, in the order eager
  # mode draws them; numbers drawn with Numo or Ruby's Random are drawn
  # once, while tracing, and become constants.
  #
  # Calls return Tensors on the function's backend that don't require
  # grad: compiled functions aren't differentiated through.
  #
  # A Compiled called while another is being traced runs its code into
  # that trace (it is inlined).
  class Compiled
    # Traces of one Compiled past which a call that traces again warns:
    # usually arguments whose shapes keep changing.
    TRACE_WARNING = 8

    # @return [Array<Layers::Module, Optim::Optimizer, Optim::EMA, Tensor>]
    attr_reader :state

    # @return [Integer] how many times the code was traced
    attr_reader :trace_count

    # @param state [Array<Layers::Module, Optim::Optimizer, Optim::EMA, Tensor>] what
    #   the code may read and change besides its arguments (see
    #   Trace.capture)
    # @param backend [Symbol, Module, nil] where the function runs; by
    #   default, the backend of the arguments and state (Trace.capture)
    # @param name [Symbol] the traced functions' name
    # @yieldparam tensors [Tensor] the arguments
    # @yieldreturn [Tensor, Array, Hash, Numeric, nil]
    # @raise [ArgumentError] without a block, or for state of the wrong kind
    def initialize(*state, backend: nil, name: :compiled, &block)
      raise ArgumentError, "Maurograd.compile needs a block or a module" unless block

      Trace.state_tensors(state) # checks the state's kinds
      @state = state.freeze
      @backend = backend && Backends.fetch(backend)
      @name = name
      @block = block
      @cache = {}
      @gradless = {}
      @trace_count = 0
      @warned = false
    end

    # Runs the function: traces it first if no trace fits the call.
    #
    # @param args [Array<Tensor, host data>]
    # @return [Tensor, Array, Hash, Numeric, nil] what the code returns,
    #   with Tensors that don't require grad
    # @raise [TraceError] for code that can't be traced (see TraceError)
    def call(*args)
      return @block.call(*args) if Trace.current

      target, args, key = lookup(args)
      # The key's traces, each kept for what the key doesn't hold: a type
      # of a tensor the code closes over, which hyperparameters are zero.
      cached(key)&.each do |trace|
        values = trace.bind_inputs(args) { nil }
        return trace.run(values) if values
      end
      trace = retrace(key, target, args)
      trace.run(trace.bind_inputs(args) { |problem| raise ArgumentError, problem })
    end

    alias_method :[], :call

    # The trace a call with these arguments runs, traced if there is none
    # yet (it doesn't run the function).
    #
    # @param args [Array<Tensor, host data>]
    # @return [Trace]
    def trace(*args)
      target, args, key = lookup(args)
      cached(key)&.first || retrace(key, target, args)
    end

    # The optimized IR function a call with these arguments runs (see
    # #trace).
    #
    # @param args [Array<Tensor, host data>]
    # @return [IR::Function]
    def function(*args) = trace(*args).optimized

    # @return [Array<Trace>] the traces kept
    def traces = @cache.values.flatten.uniq

    # Forgets the traces: the next call traces again.
    #
    # @return [self]
    def clear
      @cache.clear
      @gradless.clear
      self
    end

    # @return [String]
    def inspect = "#<#{self.class.name} @#{@name}: #{traces.size} traces>"

    alias_method :to_s, :inspect

    private

    # The call's backend, its arguments as native arrays of it, and its
    # key. Walks the state once (see Layers::Module#collect_trace_state):
    # this runs on every call.
    def lookup(args)
      tensors = []
      modules = []
      seen = {}.compare_by_identity
      @state.each do |object|
        case object
        when Layers::Module then object.collect_trace_state(seen, tensors, modules)
        when Optim::Compilable then object.params_for_trace.each { |t| seen[t] = tensors << t unless seen.key?(t) }
        else seen[object] = tensors << object unless seen.key?(object)
        end
      end
      target = @backend || args.find { |a| a.is_a?(Tensor) }&.backend || tensors.first&.backend || Maurograd.backend
      key = [target, Maurograd.grad_enabled?]
      natives = args.map do |arg|
        raise ArgumentError, "expected Tensors or host data, got #{arg.class}" if arg.is_a?(Trace::Array)

        native = Tensor.to_native(arg, target)
        key << native.shape << target.ir_dtype(native)
        native
      end
      grads = []
      tensors.each do |t|
        grad = t.grad
        key << t.object_id << t.backend << t.data.shape << t.dtype
        grad ? (grads << grad.shape << t.backend.ir_dtype(grad)) : (grads << nil)
      end
      modules.each do |m|
        key << m.object_id << m.training?
        m.class.buffer_names.each do |name|
          value = m.instance_variable_get(:"@#{name}")
          if value.nil? then key << nil
          elsif target.native?(value) then key << value.shape << target.ir_dtype(value)
          else key << value.shape << value.class
          end
        end
      end
      @state.each do |object|
        next unless object.is_a?(Optim::Compilable)

        key << object.object_id
        object.trace_array_names.each do |ivar|
          arrays = object.instance_variable_get(ivar)
          next key << nil unless arrays.is_a?(Array)

          arrays.each { |a| a ? (key << a.shape << a.class) : (key << nil) }
        end
      end
      key << grads # last: #cached looks traces up without it
      [target, natives, key]
    end

    # The traces for the key, or those for the key without the gradients
    # that don't read them.
    def cached(key)
      @cache.fetch(key) do
        traces = @gradless[key[0...-1]]
        @cache[key] = traces.dup if traces
      end
    end

    def retrace(key, target, args)
      trace = Trace.capture(*args, state: @state, backend: target, name: @name, &@block)
      @trace_count += 1
      warn_retracing if @trace_count > TRACE_WARNING
      (@gradless[key[0...-1]] ||= []) << trace unless trace.initial_grads_read?
      (@cache[key] ||= []) << trace
      trace
    end

    def warn_retracing
      return if @warned

      @warned = true
      warn "Maurograd.compile: #{@name} traced #{@trace_count} times. Each new shape or dtype of its " \
        "arguments or state traces it again: keep them fixed (e.g. drop or pad the last, smaller batch)."
    end
  end

  class << self
    # Compiles Ruby code on Tensors: traced on its first call, optimized
    # and run as one plan of kernels from then on, with the same results
    # as eager mode, bit for bit (see Compiled).
    #
    #   predict = Maurograd.compile { |x| model.call(x).softmax }
    #   probs = predict.call(x)
    #
    #   # A training step: the model and optimizer are its state, which
    #   # each call reads and updates (parameters, gradients, buffers,
    #   # the optimizer's state arrays and step count). The optimizer's
    #   # numbers are read at every call: an LR scheduler stepped between
    #   # calls (not inside them) changes the learning rate.
    #   step = Maurograd.compile(model, optimizer) do |x, y|
    #     optimizer.zero_grad
    #     loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(x), y)
    #     loss.backward
    #     optimizer.step
    #     loss
    #   end
    #   loss = step.call(x, y)
    #
    #   # A module alone: its forward pass, with the module as state.
    #   forward = Maurograd.compile(model)
    #
    # @param state [Array<Layers::Module, Optim::Optimizer, Optim::EMA, Tensor>] what
    #   the code may read and change besides its arguments; with no block,
    #   one Layers::Module, whose #call is compiled
    # @param backend [Symbol, Module, nil] where the function runs
    # @param name [Symbol, nil] the function's name (in its IR)
    # @yieldparam tensors [Tensor] the arguments
    # @yieldreturn [Tensor, Array, Hash, Numeric, nil]
    # @return [Compiled]
    # @raise [ArgumentError] with no block and not exactly one module
    def compile(*state, backend: nil, name: nil, &block)
      return Compiled.new(*state, backend: backend, name: name || :compiled, &block) if block

      unless state.size == 1 && state.first.is_a?(Layers::Module)
        raise ArgumentError, "Maurograd.compile takes a block, or one Layers::Module to compile its forward pass"
      end

      model = state.first
      Compiled.new(model, backend: backend, name: name || :forward) { |*args| model.call(*args) }
    end
  end
end
