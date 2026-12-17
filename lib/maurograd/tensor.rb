require "numo/narray"

require_relative "backends"
require_relative "backends/cpu"

require_relative "ops/add"
require_relative "ops/sub"
require_relative "ops/mul"
require_relative "ops/matmul"
require_relative "ops/power"
require_relative "ops/sum"
require_relative "ops/conv2d"
require_relative "ops/linear"
require_relative "ops/flatten"
require_relative "ops/relu"
require_relative "ops/maxpool2d"
require_relative "ops/permute"
require_relative "ops/reshape"
require_relative "ops/elementwise"
require_relative "ops/slice"
require_relative "ops/concat"
require_relative "ops/log_softmax"

module Maurograd
  # Tensor is the core data structure of Maurograd.
  #
  # A Tensor wraps:
  # - `data`: the actual numeric values, as a native array of its backend
  #   (a Numo::NArray on the default CPU backend)
  # - `grad`: the accumulated gradient dL/d(data) (same array type, lazily allocated)
  # - `creator`: the Op (operation) that created this tensor in the computation graph
  # - `backend`: where `data` lives and which code runs the math (see
  #   Maurograd::Backends)
  #
  # This mirrors the design of modern autograd frameworks:
  # - Operations (Ops) build a directed acyclic graph (DAG) of tensors.
  # - Calling backward() on a final tensor (usually the loss) propagates gradients
  #   through the graph in reverse topological order.
  #
  class Tensor
    # @return [native array] the values
    attr_reader :data

    # @return [native array, nil] dL/d(data), accumulated by backward; nil until then
    attr_accessor :grad

    # @return [Object, nil] the op that computed this tensor; nil for a leaf
    attr_accessor :creator

    # @return [Boolean] whether this tensor takes part in autograd
    attr_reader :requires_grad

    # @return [Module] where the data lives (see Backends)
    attr_reader :backend

    # Create a new Tensor.
    #
    # @param data [Numeric, Array, Numo::NArray, native array, Tensor] converted
    #   to a native array of the backend
    # @param requires_grad [Boolean] whether this tensor participates in
    #   autograd (gradients are tracked)
    # @param backend [Symbol, String, Module, nil] a backend name (e.g. :cpu,
    #   :mlx) or object; Maurograd.backend if nil
    # @raise [ArgumentError] for an unknown backend
    #
    # Notes on dtype:
    # - We default to Numo::SFloat (float32). This is the common choice in neural networks:
    #   it is faster and uses less memory than float64, with sufficient precision in practice.
    #
    def initialize(data, requires_grad: false, backend: nil)
      @backend = backend ? Backends.fetch(backend) : Maurograd.backend

      # Ensure @data is a native array of our backend (float32 by default).
      @data = Tensor.to_native(data, @backend)

      # If false, backward() becomes a no-op and gradients are not stored.
      @requires_grad = requires_grad

      # Pointer to the Op that produced this tensor.
      # This is how we traverse the computation graph during backprop.
      # Note: leaf tensors (parameters) have creator=nil
      @creator = nil

      # Gradient buffer (native array), allocated lazily.
      # Many tensors in a network never need to store gradients (e.g., inference),
      # so allocating eagerly would waste memory.
      @grad = nil

      # The IR type of the data (#type), memoized.
      @type = nil
    end

    # A Tensor around a native array of `backend`, without converting or
    # checking it: for the eager emitter (Eager::Emitter), which knows the
    # array's type from the op's type inference.
    #
    # @param data [native array] of backend
    # @param backend [Module]
    # @param type [IR::Type, nil] the array's type, if known
    # @return [Tensor] a leaf, not requiring grad
    # @private
    def self.wrap(data, backend, type = nil)
      tensor = allocate
      tensor.__send__(:init_wrapped, data, backend, type)
      tensor
    end

    # Replaces the values (e.g. a parameter's, in an optimizer step).
    #
    # @param value [native array] of this tensor's backend
    # @return [native array] value
    def data=(value)
      @type = nil
      @data = value
    end

    # The IR dtype of the values: :f32, :f64 or :i32 (nil for arrays the
    # IR has no dtype for, such as Numo::Int64).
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
    # @param x [Numeric, Array, Numo::NArray, native array, Tensor]
    # @param backend [Module]
    # @return [native array]
    def self.to_native(x, backend)
      x = x.data if x.is_a?(Tensor)
      return x if backend.native?(x)

      # A native array of another backend: go through host memory.
      x = x.to_numo if x.respond_to?(:to_numo) && !x.is_a?(Numo::NArray)
      backend.from(x)
    end

    # Name of the backend (kept for compatibility with the old `device`
    # placeholder).
    #
    # @return [Symbol] e.g. :cpu
    def device
      @backend.backend_name
    end

    # Copy of the data in host memory, as a Numo array.
    #
    # @return [Numo::NArray]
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
    # 1) Build a topological ordering of tensors reachable from `self`.
    # 2) Traverse that ordering in reverse to propagate gradients exactly once per node.
    #
    # @param gradient [native array, Numo::NArray, Tensor, nil] the initial
    #   gradient dL/d(self). If nil, this tensor must be a scalar (a loss),
    #   and the gradient is 1.
    # @return [void]
    # @raise [RuntimeError] if the gradient is omitted for a non-scalar tensor
    def backward(gradient = nil)
      # If this tensor does not require gradients, we stop immediately.
      return unless @requires_grad

      # 1) Initialize the starting gradient.
      #
      # For a scalar loss L, dL/dL = 1, so backward() can be called without arguments.
      # For non-scalars, the caller must explicitly provide a gradient of matching shape.
      if gradient.nil?
        raise "Gradient can be omitted only for scalar tensors" if size > 1
        gradient = @backend.ones(shape)
      end

      # 2) Accumulate gradient into this tensor.
      accumulate_grad(gradient)

      # 3) Build a topological ordering of the computation graph.
      #
      # We collect tensors that:
      # - are Tensors
      # - have a creator Op (i.e., are not leaf tensors)
      #
      # `visited` prevents revisiting shared nodes in DAGs.
      topo = []
      visited = Set.new

      build_topo = lambda do |t|
        # Only traverse tensors that were created by an Op.
        return unless t.is_a?(Tensor) && t.creator
        return if visited.include?(t)

        visited.add(t)

        # Recursively visit the inputs of the creator Op.
        # This walks the graph upstream.
        t.creator.inputs.each { |inp| build_topo.call(inp) }

        # Post-order push: parents first, then the node.
        topo << t
      end

      build_topo.call(self)

      # 4) Traverse in reverse topological order to run backward passes.
      #
      # Each tensor calls backward on its creator Op exactly once,
      # using the gradient accumulated in tensor.grad.
      topo.reverse_each do |t|
        t.creator&.backward(t.grad)
      end
    end

    # Accumulates gradient into this tensor.
    # This is called by Ops during the backward pass.
    #
    # @param gradient [native array, Numo::NArray, Tensor] of this tensor's shape
    # @return [void]
    def accumulate_grad(gradient)
      return unless @requires_grad

      # Ensure gradients are native arrays of our backend (not Tensors, not
      # host arrays passed in by a caller).
      gradient = Tensor.to_native(gradient, @backend)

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
      @grad = @backend.zeros(shape) if @requires_grad
    end

    # --- Basic Ops (syntactic sugar) -----------------------------------------
    #
    # These methods create new tensors by calling Ops, which:
    # - compute the forward result
    # - record graph links (creator + inputs) if gradients are required
    #
    # In Ruby we must explicitly wrap scalars/arrays into Tensor objects.

    # self + other, with broadcasting (Ops::Add).
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def +(other)
      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      Ops::Add.apply(self, other)
    end

    # The matrix product of two 2D tensors (Ops::MatMul).
    #
    # @param other [Tensor, Array, native array] [K, N], for self [M, K]
    # @return [Tensor] [M, N]
    def matmul(other)
      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      Ops::MatMul.apply(self, other)
    end

    # Transposed convolution with weight [Cin, Cout, Kh, Kw] (see
    # Ops::ConvTranspose2D).
    #
    # @param weight [Tensor] [Cin, Cout, Kh, Kw], for self [N, Cin, H, W]
    # @param bias [Tensor, nil] [Cout]
    # @param stride [Integer]
    # @param padding [Integer]
    # @param output_padding [Integer] in 0...stride
    # @return [Tensor] [N, Cout, OH, OW]
    # @raise [ArgumentError] for inconsistent shapes or arguments
    def conv_transpose2d(weight, bias = nil, stride: 1, padding: 0, output_padding: 0)
      Ops::ConvTranspose2D.apply(self, weight, bias, stride: stride, padding: padding, output_padding: output_padding)
    end

    # Convolution with a weight, stride 1, no padding and no bias (see
    # Ops::Conv2D, or Layers::Conv2D for the general case).
    #
    # @param other [Tensor, Array, native array] the weight, [C_out, C_in, KH, KW]
    # @return [Tensor] [N, C_out, H - KH + 1, W - KW + 1], for self [N, C_in, H, W]
    def conv2d(other)
      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      Ops::Conv2D.apply(self, other)
    end

    # self ** other, elementwise (Ops::Power).
    #
    # @param other [Numeric] the exponent
    # @return [Tensor]
    # @raise [ArgumentError] if the exponent isn't a number
    def **(other)
      Ops::Power.apply(self, other)
    end

    # Sum of all elements (a scalar), or over the given axes:
    # x.sum(axis: 1), x.sum(axis: [2, 3], keepdims: true). See Ops::Sum.
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to sum over; all if nil
    # @param keepdims [Boolean] keep the summed axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def sum(axis: nil, keepdims: false)
      Ops::Sum.apply(self, axis: axis, keepdims: keepdims)
    end

    # Mean of all elements, or over the given axes (same arguments as
    # #sum): the sum times 1/count, so its gradient is the upstream
    # gradient spread evenly over the elements that were averaged.
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to average over; all if nil
    # @param keepdims [Boolean] keep the averaged axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def mean(axis: nil, keepdims: false)
      axes = Ops::Sum.normalize_axes(axis, ndim)
      count = axes ? axes.map { |a| shape[a] }.reduce(1, :*) : size
      sum(axis: axis, keepdims: keepdims) * (1.0 / count)
    end

    # self - other, with broadcasting (Ops::Sub).
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def -(other)
      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      Ops::Sub.apply(self, other)
    end

    # self * other, elementwise, with broadcasting (Ops::Mul).
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def *(other)
      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      Ops::Mul.apply(self, other)
    end

    # x / y: by a number it's x * (1/y); by a Tensor, x * y**-1, so the
    # gradient comes from Mul and Power with no op of its own.
    #
    # @param other [Tensor, Numeric, Array, native array]
    # @return [Tensor]
    def /(other)
      return self * (1.0 / other) if other.is_a?(Numeric)

      other = Tensor.new(other, backend: @backend) unless other.is_a?(Tensor)
      self * (other**-1)
    end

    # -x, as x * -1.
    #
    # @return [Tensor]
    def -@
      self * -1.0
    end

    # Elementwise functions (Ops::Elementwise and its subclasses). Each
    # returns a Tensor of the same shape.

    # e^x (Ops::Exp).
    #
    # @return [Tensor] of the same shape
    def exp = Ops::Exp.apply(self)

    # The natural logarithm (Ops::Log): -Infinity at 0, NaN below.
    #
    # @return [Tensor] of the same shape
    def log = Ops::Log.apply(self)

    # 1 / (1 + e^-x) (Ops::Sigmoid).
    #
    # @return [Tensor] of the same shape
    def sigmoid = Ops::Sigmoid.apply(self)

    # The hyperbolic tangent (Ops::Tanh).
    #
    # @return [Tensor] of the same shape
    def tanh = Ops::Tanh.apply(self)

    # x * sigmoid(x) (Ops::SiLU).
    #
    # @return [Tensor] of the same shape
    def silu = Ops::SiLU.apply(self)

    # log(1 + e^x), computed without overflow.
    #
    # @return [Tensor] of the same shape
    def softplus = Ops::Softplus.apply(self)

    # log(sigmoid(x)), computed without underflow.
    #
    # @return [Tensor] of the same shape
    def log_sigmoid = Ops::LogSigmoid.apply(self)

    # x for x > 0, negative_slope * x otherwise (Ops::LeakyReLU).
    #
    # @param negative_slope [Float]
    # @return [Tensor]
    def leaky_relu(negative_slope: 0.01) = Ops::LeakyReLU.apply(self, negative_slope: negative_slope)

    # log(sum(exp(x))) over all elements or the given axes (same arguments
    # as #sum), computed without overflow; see Ops::LogSumExp.
    #
    # @param axis [Integer, Array<Integer>, nil] the axes to reduce; all if nil
    # @param keepdims [Boolean] keep the reduced axes, with size 1
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or repeated
    def logsumexp(axis: nil, keepdims: false)
      Ops::LogSumExp.apply(self, axis: axis, keepdims: keepdims)
    end

    # Log-probabilities from logits along `axis`: x - logsumexp(x).
    #
    # @param axis [Integer] the classes' axis
    # @return [Tensor] of the same shape
    def log_softmax(axis: -1)
      Ops::LogSoftmax.apply(self, axis: axis)
    end

    # Probabilities from logits along `axis`, summing to 1 there:
    # exp(log_softmax(x)), so its gradient comes from those two ops.
    #
    # @param axis [Integer] the classes' axis
    # @return [Tensor] of the same shape
    def softmax(axis: -1)
      log_softmax(axis: axis).exp
    end

    # Clips to [min, max] (either may be nil).
    #
    # @param min [Numeric, nil]
    # @param max [Numeric, nil]
    # @return [Tensor]
    # @raise [ArgumentError] without bounds, or with min > max
    def clamp(min: nil, max: nil) = Ops::Clamp.apply(self, min: min, max: max)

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

    # log |det self| for a square matrix (see Ops::LogDet).
    #
    # @return [Tensor] a scalar
    # @raise [ArgumentError] if self isn't a square matrix
    def logdet = Ops::LogDet.apply(self)

    # x with self x = b, for a square matrix self (see Ops::Solve).
    #
    # @param b [Tensor, Array, native array] [n] or [n, k], for self [n, n]
    # @return [Tensor] x, of b's shape
    # @raise [ArgumentError] if self isn't square or b's shape doesn't match it
    def solve(b)
      b = Tensor.new(b, backend: @backend) unless b.is_a?(Tensor)
      Ops::Solve.apply(self, b)
    end

    # self W^T + b (Ops::Linear).
    #
    # @param weight [Tensor, Array, native array] [Out, In], for self [N, In]
    # @param bias [Tensor, Array, native array, nil] [Out]
    # @return [Tensor] [N, Out]
    def linear(weight, bias = nil)
      weight = Tensor.new(weight, backend: @backend) unless weight.is_a?(Tensor)
      bias = Tensor.new(bias, backend: @backend) if bias && !bias.is_a?(Tensor)
      Ops::Linear.apply(self, weight, bias)
    end

    # [N, d1, ..., dk] -> [N, d1 * ... * dk] (Ops::Flatten).
    #
    # @return [Tensor]
    def flatten
      Ops::Flatten.apply(self)
    end

    # Same elements in the same (row-major) order, in a new shape:
    # reshape(6, 4), reshape([6, 4]), or reshape(2, -1) to infer one
    # dimension. The element count must not change.
    #
    # An autograd op (Ops::Reshape). It regroups elements and never moves
    # them, so it is not a substitute for permute/transpose: [2, 3] ->
    # [3, 2] by reshape is not the transposed matrix.
    #
    # @param shape [Array<Integer>] the dimensions, or one Array of them; one may be -1
    # @return [Tensor]
    # @raise [ArgumentError] if the shape can't hold the tensor's elements
    def reshape(*shape)
      shape = shape.first if shape.length == 1 && shape.first.is_a?(Array)
      Ops::Reshape.apply(self, shape)
    end

    # The elements in `range` along `axis` (Ops::Slice): x.slice(1, 0...4)
    # is x[:, 0:4] in NumPy. Any Ruby Range works, including negative and
    # endless ones: x.slice(-1, -2..) is the last two along the last axis.
    #
    # @param axis [Integer] negative axes count from the end
    # @param range [Range<Integer>]
    # @return [Tensor]
    # @raise [ArgumentError] for an axis out of range or a range that selects nothing
    def slice(axis, range)
      Ops::Slice.apply(self, axis, range)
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
    def chunk(n, axis: 0)
      raise ArgumentError, "chunk needs a positive number of parts, got #{n.inspect}" unless n.is_a?(Integer) && n.positive?

      axis = Ops::Sum.normalize_axes(axis, ndim).first
      step = (shape[axis] + n - 1) / n
      (0...shape[axis]).step(step).map { |start| slice(axis, start...(start + step)) }
    end

    # max(0, x), elementwise (Ops::ReLU).
    #
    # @return [Tensor]
    def relu
      Ops::ReLU.apply(self)
    end

    # Nearest-neighbor upsampling of an NCHW tensor: each pixel becomes a
    # scale x scale block, [N, C, H, W] -> [N, C, H * scale, W * scale].
    # Built from reshape and a broadcast multiplication, whose backward sums
    # each block's gradients back into its pixel.
    #
    # @param scale [Integer] positive
    # @return [Tensor] [N, C, H * scale, W * scale]
    # @raise [ArgumentError] unless self is 4-dimensional and scale a positive Integer
    def upsample2d(scale = 2)
      raise ArgumentError, "upsample2d expects an NCHW tensor, got #{shape.inspect}" unless ndim == 4
      raise ArgumentError, "scale must be a positive Integer, got #{scale.inspect}" unless scale.is_a?(Integer) && scale.positive?

      n, c, h, w = shape
      blocks = Tensor.new(@backend.ones([1, 1, 1, scale, 1, scale]), backend: @backend)
      (reshape(n, c, h, 1, w, 1) * blocks).reshape(n, c, h * scale, w * scale)
    end

    # Max pooling of an NCHW tensor (Ops::MaxPool2D).
    #
    # @param kernel_size [Integer, Array<Integer>] K, or [KH, KW]
    # @param stride [Integer, nil] the step between windows; KH if nil
    # @param padding [Integer] zeros added on each side of H and W
    # @return [Tensor] [N, C, OH, OW]
    def maxpool2d(kernel_size, stride: nil, padding: 0)
      kh, kw = kernel_size.is_a?(Integer) ? [kernel_size, kernel_size] : kernel_size
      Ops::MaxPool2D.apply(self, kh, kw, stride, padding)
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
      @data = target.from(@backend.to_numo(@data))
      @grad = target.from(@backend.to_numo(@grad)) if @grad
      @backend = target
      self
    end

    # Swap two axes of a tensor.
    #
    # This is the typical "transpose" used in neural nets:
    # - For matrices (2D): swap rows and columns.
    # - For NCHW images (4D): swap H and W (or other chosen axes) without permuting everything.
    #
    # Why not call Numo's transpose() directly with no args?
    # -----------------------------------------------------
    # Numo::NArray#transpose with no arguments reverses ALL axes.
    # For a 4D tensor [N, C, H, W], that would become [W, H, C, N],
    # which is almost never what we want in CNNs.
    #
    # Therefore this method swaps only two axes (default: the last two).
    # It is an autograd op (Ops::Permute): gradients flow back through it.
    #
    # @param ax0 [Integer]
    # @param ax1 [Integer]
    # @return [Tensor]
    def transpose(ax0 = -2, ax1 = -1)
      axes = (0...ndim).to_a
      axes[ax0], axes[ax1] = axes[ax1], axes[ax0]
      Ops::Permute.apply(self, axes)
    end

    # Permute tensor axes arbitrarily.
    #
    # This is useful to change data layout conventions, e.g.:
    # - NCHW -> NHWC: permute(0, 2, 3, 1)
    # - NHWC -> NCHW: permute(0, 3, 1, 2)
    #
    # Notes:
    # - It is an autograd op (Ops::Permute): gradients flow back through it.
    # - Negative axes count from the end; the axes must be a permutation of
    #   0...ndim, or it raises ArgumentError.
    # - On the CPU backend the result may be a strided Numo view; the kernels
    #   that need contiguous memory copy it themselves.
    #
    # @param axes [Array<Integer>] a permutation of 0...ndim
    # @return [Tensor]
    # @raise [ArgumentError] if the axes aren't a permutation
    def permute(*axes)
      Ops::Permute.apply(self, axes)
    end

    private

    # Sets up a Tensor made by Tensor.wrap.
    def init_wrapped(data, backend, type)
      @backend = backend
      @data = data
      @type = type
      @requires_grad = false
      @creator = nil
      @grad = nil
    end
  end
end
