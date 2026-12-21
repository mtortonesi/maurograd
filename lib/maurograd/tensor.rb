require_relative "backends"
require_relative "backends/cpu"

require_relative "autograd"

module Maurograd
  # Tensor is the core data structure of Maurograd.
  #
  # A Tensor wraps:
  # - `data`: the actual numeric values, as a native array of its backend
  #   (a Maurograd::CPU::Array on the default CPU backend)
  # - `grad`: the accumulated gradient dL/d(data) (same array type, lazily allocated)
  # - `creator`: the Autograd::Node that recorded the operation which computed
  #   this tensor (nil for a leaf, or outside the graph)
  # - `backend`: where `data` lives and which code runs the math (see
  #   Maurograd::Backends)
  #
  # This mirrors the design of modern autograd frameworks:
  # - Operations (run by the eager emitter, Eager::Emitter) build a directed
  #   acyclic graph (DAG) of tensors.
  # - Calling backward() on a final tensor (usually the loss) propagates gradients
  #   through the graph in reverse topological order.
  #
  class Tensor
    # @return [native array] the values
    attr_reader :data

    # @return [native array, nil] dL/d(data), accumulated by backward; nil until then
    def grad
      grad_read if @grad_watch
      @grad
    end

    # @return [Object, nil] the op that computed this tensor; nil for a leaf
    attr_accessor :creator

    # @return [Boolean] whether this tensor takes part in autograd
    attr_reader :requires_grad

    # @return [Module] where the data lives (see Backends)
    attr_reader :backend

    # Create a new Tensor.
    #
    # @param data [Numeric, Array, Maurograd::CPU::Array, native array,
    #   Tensor, Numo::NArray] converted to a native array of the backend
    #   (Ruby numbers and Arrays as float32; Numo arrays need Numo loaded)
    # @param requires_grad [Boolean] whether this tensor participates in
    #   autograd (gradients are tracked)
    # @param backend [Symbol, String, Module, nil] a backend name (e.g. :cpu,
    #   :mlx) or object; Maurograd.backend if nil
    # @raise [ArgumentError] for an unknown backend
    #
    # Ruby data defaults to float32, the common choice in neural networks:
    # faster than float64 and smaller, with enough precision in practice.
    def initialize(data, requires_grad: false, backend: nil)
      @backend = backend ? Backends.fetch(backend) : Maurograd.backend

      # Ensure @data is a native array of our backend (float32 by default).
      @data = Tensor.to_native(data, @backend)

      # If false, backward() becomes a no-op and gradients are not stored.
      @requires_grad = requires_grad

      # This backend's eager emitter, looked up on first use (see #eager).
      @eager = nil

      # Pointer to the Op that produced this tensor.
      # This is how we traverse the computation graph during backprop.
      # Note: leaf tensors (parameters) have creator=nil
      @creator = nil

      # Gradient buffer (native array), allocated lazily.
      # Many tensors in a network never need to store gradients (e.g., inference),
      # so allocating eagerly would waste memory.
      @grad = nil

      # (@grad_watch: while a trace records, the trace, until the gradient
      # it started with is read or replaced; see #swap_for_trace. Set only
      # on the state tensors a trace swaps, so as not to make every Tensor
      # larger.)

      # The IR type of the data (#type), memoized.
      @type = nil
    end

    # Replaces the data, backend and gradient, for a trace (see
    # Trace.capture), which swaps a state tensor's for traced ones while it
    # records, and back afterwards.
    #
    # With a watch (the trace), the tensor tells it (Trace#initial_grad_read)
    # if the code reads the gradient it starts with, nil or not, before
    # replacing it (#zero_grad, #grad=): a trace whose code never does
    # serves calls whatever the gradients are.
    #
    # @param data [native array]
    # @param backend [Module]
    # @param grad [native array, nil]
    # @param watch [Trace, nil]
    # @return [Array(Object, Module, Object)] the previous data, backend and gradient
    # @private
    def swap_for_trace(data, backend, grad, watch = nil)
      previous = [@data, @backend, @grad]
      @grad_watch = watch
      @data = data
      @backend = backend
      @grad = grad
      @type = nil
      @eager = nil
      previous
    end

    # Stops telling a trace about the gradient (see #swap_for_trace).
    #
    # @return [void]
    # @private
    def unwatch_grad
      @grad_watch = nil
    end

    # A Tensor around a native array of `backend`, without converting or
    # checking it: for the eager emitter (Eager::Emitter), which knows the
    # array's type from the op's type inference.
    #
    # @param data [native array] of backend
    # @param backend [Module]
    # @param type [IR::Type, nil] the array's type, if known
    # @param creator [Autograd::Node, nil] what computed it: then the
    #   tensor requires grad; a leaf not requiring grad if nil
    # @param emitter [Eager::Emitter, nil] the backend's emitter, if at hand
    # @return [Tensor]
    # @private
    def self.wrap(data, backend, type = nil, creator = nil, emitter = nil)
      tensor = allocate
      tensor.__send__(:init_wrapped, data, backend, type, creator, emitter)
      tensor
    end

    # Replaces the values (e.g. a parameter's, in an optimizer step).
    #
    # @param value [native array, host data] a native array of this
    #   tensor's backend, or host data (a Maurograd::CPU::Array, a Numo
    #   array, nested Arrays, a number), converted to one
    # @return [native array, host data] value
    def data=(value)
      @type = nil
      @data = @backend.from(value)
    end

    # Replaces the gradient.
    #
    # @param value [native array, host data, nil] as for #data=; nil
    #   clears it
    # @return [native array, host data, nil] value
    def grad=(value)
      @grad_watch = nil if @grad_watch
      @grad = value.nil? ? nil : @backend.from(value)
    end

    # The IR dtype of the values: :f32, :f64 or :i32 (nil for arrays the
    # IR has no dtype for).
    #
    # @return [Symbol, nil]
    def dtype = @backend.ir_dtype(@data)

    # The IR type of the values: shape and dtype.
    #
    # @return [IR::Type]
    # @raise [ArgumentError] for values with no IR dtype
    def type
      @type ||= begin
        dtype = self.dtype
        raise ArgumentError, "a tensor of #{@data.class} has no IR dtype (#{IR::DTYPES.join(", ")})" unless dtype

        IR::Type.intern(@data.shape, dtype)
      end
    end

    # Lets a Ruby number come first in arithmetic (2.0 - x, 0.5 * x): it
    # becomes a 0-dimensional constant of this tensor's dtype and backend.
    #
    # @param other [Numeric]
    # @return [Array(Tensor, Tensor)] [the constant, self]
    # @raise [TypeError] for anything but a Numeric
    def coerce(other)
      raise TypeError, "#{other.class} can't be coerced into Maurograd::Tensor" unless other.is_a?(Numeric)

      [Eager.emitter(@backend).constant(value: other, dtype: dtype), self]
    end

    # Converts `x` (host data, a Tensor, or a native array of any backend)
    # into a native array of `backend`, copying only when needed.
    #
    # @param x [Numeric, Array, Maurograd::CPU::Array, native array, Tensor, Numo::NArray]
    # @param backend [Module]
    # @return [native array]
    def self.to_native(x, backend)
      x = x.data if x.is_a?(Tensor)
      return x if backend.native?(x)

      # Host data, or a native array of another backend, which goes
      # through host memory (see Maurograd::CPU.host).
      backend.from(x)
    end

    # Name of the backend (kept for compatibility with the old `device`
    # placeholder).
    #
    # @return [Symbol] e.g. :cpu
    def device
      @backend.backend_name
    end

    # The values in host memory, as a CPU array (on the CPU backend, the
    # data itself, which is never changed in place).
    #
    # @return [Maurograd::CPU::Array]
    def to_host
      @backend.to_host(@data)
    end

    # A copy of the values as a Numo array. Needs Numo, which Maurograd
    # doesn't depend on: `require "numo/narray"` first.
    #
    # @return [Numo::NArray]
    # @raise [LoadError] if Numo isn't loaded
    def to_numo
      @backend.to_numo(@data)
    end

    # The value of a one-element tensor (e.g. a loss), as a Ruby Float.
    #
    # @return [Float]
    # @raise [ArgumentError] if the tensor has more than one element
    def item
      @backend.item(@data)
    end

    # @return [Array<Integer>] the dimensions
    def shape
      @data.shape
    end

    # @return [Integer] the number of dimensions
    def ndim
      shape.length
    end

    # @return [Integer] the number of elements
    def size
      shape.reduce(1, :*)
    end

    # Start backpropagation from this tensor.
    #
    # Autograd contract:
    # ------------------
    # backward() accumulates gradients into `.grad` and then propagates them to
    # upstream tensors using the `.creator` links (the computation graph).
    #
    # Why we need a topological traversal (not simple recursion):
    # ----------------------------------------------------------
    # Modern neural networks often have DAG-shaped graphs, not chains:
    # - skip connections (ResNet)
    # - multi-branch modules (Inception)
    # - U-Nets with concatenations
    #
    # In a DAG, a tensor may contribute to the output through multiple paths.
    # Its gradient must be the SUM of contributions from all downstream branches.
    #
    # If we do naive recursion, we risk:
    # - calling backward on a shared parent multiple times before all child gradients
    #   have been accumulated
    # - redundant work / exponential blow-ups
    # - deep recursion / stack overflows
    #
    # The robust solution is:
    # 1) Build a topological ordering of the creators (ops) reachable from `self`.
    # 2) Traverse that ordering in reverse to propagate gradients exactly once
    #    per creator (see Autograd.backpropagate).
    #
    # Gradient recording is off meanwhile: the gradient rules' own ops build
    # no graph.
    #
    # @param gradient [native array, host data, Tensor, nil] the initial
    #   gradient dL/d(self), of this tensor's shape (converted to its
    #   dtype). If nil, this tensor must be a scalar (a loss), and the
    #   gradient is 1.
    # @return [void]
    # @raise [RuntimeError] if the gradient is omitted for a non-scalar tensor
    # @raise [ArgumentError] for a gradient of another shape
    def backward(gradient = nil)
      # If this tensor does not require gradients, we stop immediately.
      return unless @requires_grad

      accumulate_grad(initial_gradient(gradient))
      Autograd.backpropagate(self)
    end

    # Accumulates gradient into this tensor.
    # This is called by the graph's nodes during the backward pass.
    #
    # @param gradient [native array, host data, Tensor] of this tensor's shape
    # @return [void]
    def accumulate_grad(gradient)
      return unless @requires_grad

      # Ensure gradients are native arrays of our backend (not Tensors, not
      # host arrays passed in by a caller).
      gradient = Tensor.to_native(gradient, @backend)

      grad_read if @grad_watch
      @grad = @grad ? (@grad + gradient) : gradient
    end

    # Reset gradient buffer to zeros (common at the start of each training step).
    #
    # Note:
    # - We allocate a new zero array of the same shape as data.
    # - For memory/performance, some frameworks reuse buffers; here we keep it simple.
    #
    # @return [void]
    def zero_grad
      return unless @requires_grad

      @grad_watch = nil if @grad_watch
      @grad = @backend.zeros(shape)
    end

    # --- Operations ------------------------------------------------------
    #
    # Each runs one or more of the IR's ops through the eager emitter
    # (Eager::Emitter) of this tensor's backend, which records the graph
    # (Autograd::Node) when an operand requires grad; the methods built
    # from several ops are IR::Compositions.
    #
    # Operands must share a dtype (no automatic conversions: see #cast).
    # Ruby numbers and Arrays, which have no dtype of their own, take this
    # tensor's; native arrays must already have it.

    # self + other, with broadcasting.
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    # @raise [ArgumentError] for shapes that don't broadcast, or another dtype
    def +(other) = eager.add(self, operand(other))

    # self - other, with broadcasting.
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def -(other) = eager.sub(self, operand(other))

    # self * other, elementwise, with broadcasting.
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def *(other) = eager.mul(self, operand(other))

    # self / other, elementwise, with broadcasting (floating-point only).
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def /(other) = eager.div(self, operand(other))

    # -self.
    #
    # @return [Tensor]
    def -@ = eager.neg(self)

    # self ** exponent, elementwise.
    #
    # @param other [Numeric] the exponent
    # @return [Tensor]
    # @raise [ArgumentError] if the exponent isn't a number
    def **(other) = eager.pow(self, exponent: other)

    # The matrix product: [M, K] x [K, N] -> [M, N] (and batched, see the
    # IR's matmul op).
    #
    # @param other [Tensor, Array, native array] [K, N], for self [M, K]
    # @return [Tensor] [M, N]
    # @raise [ArgumentError] for shapes that don't match
    def matmul(other) = eager.matmul(self, operand(other))

    # Transposed convolution with weight [Cin, Cout, Kh, Kw] (PyTorch's
    # layout), plus a bias per output channel: the gradient of #conv2d with
    # respect to its input, used for upsampling.
    #
    # @param weight [Tensor, Array, native array] [Cin, Cout, Kh, Kw], for self [N, Cin, H, W]
    # @param bias [Tensor, Array, native array, nil] [Cout]
    # @param stride [Integer]
    # @param padding [Integer]
    # @param output_padding [Integer, Array<Integer>] in 0...stride; or [along H, along W]
    # @return [Tensor] [N, Cout, OH, OW]
    # @raise [ArgumentError] for inconsistent shapes or arguments
    def conv_transpose2d(weight, bias = nil, stride: 1, padding: 0, output_padding: 0)
      IR::Compositions.conv_transpose2d(eager, self, operand(weight), bias && operand(bias),
        stride: stride, padding: padding, output_padding: output_padding)
    end

    # Convolution of an NCHW tensor with a weight, plus a bias per output
    # channel (Layers::Conv2D owns them).
    #
    # @param weight [Tensor, Array, native array] [C_out, C_in, KH, KW]
    # @param bias [Tensor, Array, native array, nil] [C_out]
    # @param stride [Integer]
    # @param padding [Integer] zeros added on each side of H and W
    # @return [Tensor] [N, C_out, OH, OW], OH = (H + 2 padding - KH) / stride + 1
    # @raise [ArgumentError] for inconsistent shapes or arguments
    def conv2d(weight, bias = nil, stride: 1, padding: 0)
      IR::Compositions.conv2d(eager, self, operand(weight), bias && operand(bias), stride: stride, padding: padding)
    end

    # Sum of all elements (a scalar), or over the given axes:
    # x.sum(axis: 1), x.sum(axis: [2, 3], keepdims: true). axis: [] sums
    # over nothing (the identity).
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to sum over; all if nil
    # @param keepdims [Boolean] keep the summed axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def sum(axis: nil, keepdims: false) = eager.reduce_sum(self, axes: axis, keepdims: keepdims)

    # Mean of all elements, or over the given axes (same arguments as
    # #sum): the sum times 1/count.
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to average over; all if nil
    # @param keepdims [Boolean] keep the averaged axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def mean(axis: nil, keepdims: false) = IR::Compositions.mean(eager, self, axis: axis, keepdims: keepdims)

    # Elementwise functions: each returns a Tensor of the same shape.

    # e^x.
    #
    # @return [Tensor] of the same shape
    def exp = eager.exp(self)

    # The natural logarithm: -Infinity at 0, NaN below.
    #
    # @return [Tensor] of the same shape
    def log = eager.log(self)

    # 1 / (1 + e^-x).
    #
    # @return [Tensor] of the same shape
    def sigmoid = eager.logistic(self)

    # The hyperbolic tangent.
    #
    # @return [Tensor] of the same shape
    def tanh = eager.tanh(self)

    # x * sigmoid(x).
    #
    # @return [Tensor] of the same shape
    def silu = IR::Compositions.silu(eager, self)

    # log(1 + e^x), computed without overflow.
    #
    # @return [Tensor] of the same shape
    def softplus = IR::Compositions.softplus(eager, self)

    # log(sigmoid(x)), computed without underflow.
    #
    # @return [Tensor] of the same shape
    def log_sigmoid = IR::Compositions.log_sigmoid(eager, self)

    # x for x > 0, negative_slope * x otherwise.
    #
    # @param negative_slope [Float]
    # @return [Tensor]
    def leaky_relu(negative_slope: 0.01) = IR::Compositions.leaky_relu(eager, self, negative_slope: negative_slope)

    # max(0, x), elementwise.
    #
    # @return [Tensor]
    def relu = eager.relu(self)

    # Clips to [min, max] (either may be nil).
    #
    # @param min [Numeric, nil]
    # @param max [Numeric, nil]
    # @return [Tensor]
    # @raise [ArgumentError] without bounds, or with min > max
    def clamp(min: nil, max: nil) = IR::Compositions.clamp(eager, self, min: min, max: max)

    # log(sum(exp(x))) over all elements or the given axes (same arguments
    # as #sum), computed without overflow.
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to reduce; all if nil
    # @param keepdims [Boolean] keep the reduced axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def logsumexp(axis: nil, keepdims: false) = eager.logsumexp(self, axes: axis, keepdims: keepdims)

    # Log-probabilities from logits along `axis`: x - logsumexp(x).
    #
    # @param axis [Integer] the classes' axis
    # @return [Tensor] of the same shape
    def log_softmax(axis: -1) = eager.log_softmax(self, axis: axis)

    # Probabilities from logits along `axis`, summing to 1 there:
    # exp(log_softmax(x)).
    #
    # @param axis [Integer] the classes' axis
    # @return [Tensor] of the same shape
    def softmax(axis: -1) = IR::Compositions.softmax(eager, self, axis: axis)

    # The same values in another dtype (:f32, :f64 or :i32): operations
    # never convert dtypes by themselves. Gradients flow back through the
    # conversion to floating-point tensors.
    #
    #   x64 = x.cast(:f64)
    #
    # @param dtype [Symbol]
    # @return [Tensor]
    # @raise [ArgumentError] for an unknown dtype
    def cast(dtype) = eager.cast(self, dtype: dtype)

    # The same data, cut off from the graph: a new leaf tensor that doesn't
    # require grad, so nothing is backpropagated through it. Use it to treat
    # a value as a constant, e.g. a GAN generator's samples when training
    # the discriminator. The data is shared, not copied (ops never modify
    # their inputs, so that's safe).
    #
    # @return [Tensor]
    def detach
      Tensor.new(@data, backend: @backend)
    end

    # log |det self| for a square matrix.
    #
    # @return [Tensor] a scalar
    # @raise [ArgumentError] if self isn't a square matrix
    def logdet = eager.logdet(self)

    # x with self x = b, for a square matrix self.
    #
    # @param b [Tensor, Array, native array] [n] or [n, k], for self [n, n]
    # @return [Tensor] x, of b's shape
    # @raise [ArgumentError] if self isn't square or b's shape doesn't match it
    def solve(b) = eager.solve(self, operand(b))

    # self W^T + b.
    #
    # @param weight [Tensor, Array, native array] [Out, In], for self [N, In]
    # @param bias [Tensor, Array, native array, nil] [Out]
    # @return [Tensor] [N, Out]
    # @raise [ArgumentError] if self's last dimension isn't In
    def linear(weight, bias = nil)
      IR::Compositions.linear(eager, self, operand(weight), bias && operand(bias))
    end

    # [N, d1, ..., dk] -> [N, d1 * ... * dk].
    #
    # @return [Tensor]
    def flatten = IR::Compositions.flatten(eager, self)

    # Same elements in the same (row-major) order, in a new shape:
    # reshape(6, 4), reshape([6, 4]), or reshape(2, -1) to infer one
    # dimension. The element count must not change.
    #
    # It regroups elements and never moves them, so it is not a substitute
    # for permute/transpose: [2, 3] -> [3, 2] by reshape is not the
    # transposed matrix.
    #
    # @param shape [Array<Integer>] the dimensions, or one Array of them; one may be -1
    # @return [Tensor]
    # @raise [ArgumentError] if the shape can't hold the tensor's elements
    def reshape(*shape)
      shape = shape.first if shape.length == 1 && shape.first.is_a?(Array)
      eager.reshape(self, shape: Tensor.resolve_shape(shape, size))
    end

    # The elements in `range` along `axis`: x.slice(1, 0...4) is x[:, 0:4]
    # in NumPy. Any Ruby Range works, including negative and endless ones:
    # x.slice(-1, -2..) is the last two along the last axis.
    #
    # @param axis [Integer] negative axes count from the end
    # @param range [Range<Integer>]
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or a range that selects nothing
    def slice(axis, range)
      axis = IR::OpDef.normalize_axis(axis, ndim)
      start, stop = Tensor.resolve_range(range, shape[axis])
      eager.slice(self, axis: axis, start: start, stop: stop)
    end

    # Splits the tensor into `n` parts along `axis`, as consecutive slices
    # of equal size (the last one smaller if the size isn't a multiple of
    # n, so there may be fewer than n parts, as in PyTorch):
    #
    #   mean, log_var = encoder.call(x).chunk(2, axis: 1)
    #
    # @param n [Integer] the number of parts, positive
    # @param axis [Integer] negative axes count from the end
    # @return [Array<Tensor>]
    # @raise [ArgumentError] for a non-positive n or an axis out of range
    def chunk(n, axis: 0) = IR::Compositions.chunk(eager, self, n, axis: axis)

    # Nearest-neighbor upsampling of an NCHW tensor: each pixel becomes a
    # scale x scale block, [N, C, H, W] -> [N, C, H * scale, W * scale].
    #
    # @param scale [Integer] positive
    # @return [Tensor] [N, C, H * scale, W * scale]
    # @raise [ArgumentError] unless self is 4-dimensional and scale a positive Integer
    def upsample2d(scale = 2) = IR::Compositions.upsample2d(eager, self, scale)

    # Max pooling of an NCHW tensor. Padding cells count as zeros; on ties
    # the gradient goes to the window's first maximum.
    #
    # @param kernel_size [Integer, Array<Integer>] K, or [KH, KW]
    # @param stride [Integer, nil] the step between windows; KH if nil
    # @param padding [Integer] zeros added on each side of H and W
    # @return [Tensor] [N, C, OH, OW]
    # @raise [ArgumentError] for inconsistent shapes or arguments
    def maxpool2d(kernel_size, stride: nil, padding: 0)
      kh, kw = kernel_size.is_a?(Integer) ? [kernel_size, kernel_size] : kernel_size
      eager.maxpool2d(self, kernel: [kh, kw], stride: stride || kh, padding: padding)
    end

    # Moves this tensor (data and gradient) to another backend, in place,
    # and returns self. In place, so that everything holding this Tensor
    # (layers, optimizers) keeps working with it. Meant for leaf tensors
    # such as parameters, not for tensors in the middle of a graph.
    #
    # @param backend [Symbol, String, Module] e.g. :mlx
    # @return [Tensor] self
    # @raise [ArgumentError] for an unknown backend
    def to(backend)
      target = Backends.fetch(backend)
      return self if target.equal?(@backend)

      @type = nil
      @eager = nil
      @data = target.from(@backend.to_host(@data))
      @grad = target.from(@backend.to_host(@grad)) if @grad
      @backend = target
      self
    end

    # Swaps two axes (by default the last two: a matrix's transpose). For
    # NCHW images, transpose(2, 3) swaps H and W. Unlike NumPy's transpose,
    # it never reverses all the axes.
    #
    # @param ax0 [Integer]
    # @param ax1 [Integer]
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range
    def transpose(ax0 = -2, ax1 = -1) = IR::Compositions.swapaxes(eager, self, ax0, ax1)

    # Permutes the axes arbitrarily, e.g. NCHW -> NHWC: permute(0, 2, 3, 1).
    # Negative axes count from the end. On the CPU backend the result may
    # be a strided view; the kernels that need contiguous memory copy
    # it themselves.
    #
    # @param axes [Array<Integer>] a permutation of 0...ndim
    # @return [Tensor]
    # @raise [ArgumentError] if the axes aren't a permutation
    def permute(*axes) = eager.transpose(self, perm: Tensor.normalize_perm(axes, ndim))

    # Resolves a requested `shape` for a tensor of `size` elements: checks
    # the dimensions and replaces a -1 with the size it must have.
    #
    # @param shape [Array<Integer>] non-negative dimensions, and at most one -1
    # @param size [Integer] the number of elements
    # @return [Array<Integer>] the concrete shape
    # @raise [ArgumentError] for invalid dimensions or a shape that doesn't hold size elements
    # @private
    def self.resolve_shape(shape, size)
      unless shape.all? { |d| d.is_a?(Integer) && (d >= 0 || d == -1) }
        raise ArgumentError, "reshape dimensions must be non-negative Integers or a single -1, got #{shape.inspect}"
      end

      inferred = shape.count(-1)
      raise ArgumentError, "reshape can infer only one dimension, got #{shape.inspect}" if inferred > 1

      known = shape.reject { |d| d == -1 }.reduce(1, :*)
      if inferred == 1
        raise ArgumentError, "cannot reshape #{size} elements into #{shape.inspect}" if known.zero? || size % known != 0

        return shape.map { |d| (d == -1) ? size / known : d }
      end
      raise ArgumentError, "cannot reshape #{size} elements into #{shape.inspect}" unless known == size

      shape
    end

    # Turns `range` (any Ruby Range of Integers: 1...3, 2.., ..-1, -2..)
    # into [start, stop] with 0 <= start < stop <= size, stop excluded, as
    # Array#[] reads ranges.
    #
    # @param range [Range<Integer>]
    # @param size [Integer] the size of the axis
    # @return [Array<Integer>] [start, stop]
    # @raise [ArgumentError] for a range of non-Integers, or one that selects nothing
    # @private
    def self.resolve_range(range, size)
      raise ArgumentError, "slice needs a Range, got #{range.inspect}" unless range.is_a?(Range)

      first = range.begin || 0
      last = range.end
      integers = first.is_a?(Integer) && (last.nil? || last.is_a?(Integer))
      raise ArgumentError, "slice ranges must be of Integers, got #{range.inspect}" unless integers

      start = first.negative? ? first + size : first
      stop = if last.nil? then size
      elsif last.negative? then last + size + (range.exclude_end? ? 0 : 1)
      else last + (range.exclude_end? ? 0 : 1)
      end
      stop = stop.clamp(0, size)
      raise ArgumentError, "range #{range.inspect} selects nothing from an axis of size #{size}" if start.negative? || start >= stop

      [start, stop]
    end

    # Normalizes the axes of a permutation (negative axes count from the
    # end) and checks that they are one, of 0...ndim.
    #
    # @param axes [Array<Integer>]
    # @param ndim [Integer]
    # @return [Array<Integer>]
    # @raise [ArgumentError] if axes isn't a permutation of 0...ndim
    # @private
    def self.normalize_perm(axes, ndim)
      unless axes.length == ndim
        raise ArgumentError, "permute needs #{ndim} axes for a #{ndim}-dimensional tensor, got #{axes.inspect}"
      end

      normalized = axes.map do |a|
        raise ArgumentError, "axes must be Integers, got #{axes.inspect}" unless a.is_a?(Integer)

        a.negative? ? a + ndim : a
      end
      raise ArgumentError, "axes #{axes.inspect} are not a permutation of 0...#{ndim}" unless normalized.sort == (0...ndim).to_a

      normalized
    end

    private

    # The eager emitter of this tensor's backend.
    def eager = @eager ||= Eager.emitter(@backend)

    # `other` as a Tensor on this backend, for an operation with self:
    # Ruby numbers become constants, and Arrays tensors, of self's dtype;
    # Tensors and native arrays are kept as they are.
    def operand(other)
      case other
      when Tensor then other
      when Numeric then eager.constant(value: other, dtype: dtype)
      when Array
        data = @backend.from(other)
        data = @backend.ir_kernels.cast(data, dtype) unless @backend.ir_dtype(data) == dtype
        Tensor.wrap(data, @backend)
      else Tensor.new(other, backend: @backend)
      end
    end

    # Sets up a Tensor made by Tensor.wrap.
    # Tells the watching trace the gradient the tensor started with was
    # read (see #swap_for_trace).
    def grad_read
      @grad_watch.initial_grad_read
      @grad_watch = nil
    end

    def init_wrapped(data, backend, type, creator, emitter)
      @eager = emitter
      @backend = backend
      @data = data
      @type = type
      @requires_grad = !creator.nil?
      @creator = creator
      @grad = nil
    end

    # The gradient backward starts from, as a native array of this
    # tensor's shape and dtype (host data and other dtypes are converted).
    def initial_gradient(gradient)
      if gradient.nil?
        raise "Gradient can be omitted only for scalar tensors" if size > 1

        gradient = @backend.ones(shape)
      else
        gradient = Tensor.to_native(gradient, @backend)
        raise ArgumentError, "the gradient has shape #{gradient.shape.inspect}, the tensor #{shape.inspect}" unless gradient.shape == shape
      end
      dtype = self.dtype
      (dtype && @backend.ir_dtype(gradient) != dtype) ? @backend.ir_kernels.cast(gradient, dtype) : gradient
    end
  end
end

module Maurograd
  # x with a x = b: Maurograd.solve(a, b), the same as a.solve(b).
  #
  # @param a [Tensor] [n, n], invertible
  # @param b [Tensor] [n] or [n, k]
  # @return [Tensor] x, of b's shape
  # @raise [ArgumentError] if a isn't square or b's shape doesn't match it
  def self.solve(a, b) = a.solve(b)

  # Joins tensors along an existing axis:
  #
  #   h = Maurograd.concat([decoder_features, skip], axis: 1)
  #
  # @param tensors [Array<Tensor>] of the same shape except along axis
  # @param axis [Integer] negative axes count from the end
  # @return [Tensor] with the sum of their sizes along axis
  # @raise [ArgumentError] for an empty list, non-Tensors, or mismatched shapes
  def self.concat(tensors, axis: 0)
    raise ArgumentError, "concat needs a non-empty Array of Tensors" unless tensors.is_a?(Array) && !tensors.empty? && tensors.all?(Tensor)

    Eager.emitter(tensors.first.backend).concat(*tensors, axis: axis)
  end
end
