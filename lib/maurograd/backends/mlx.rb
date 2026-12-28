# A plain require, not require_relative: installed as a gem, this file is in
# maurograd-mlx while backends.rb is in maurograd.
require "maurograd/backends"

# MLX runs float32 matrix products in TF32 on GPUs that support it (e.g.
# Apple M5): faster, but only ~10 mantissa bits, i.e. ~1e-3 relative error,
# where the CPU backend gives ~1e-7. Like PyTorch, we default to full float32
# precision; set MLX_ENABLE_TF32=1 in the environment to trade it for speed.
# (MLX reads the variable once, on first use.)
ENV["MLX_ENABLE_TF32"] ||= "0"

# Load the optional maurograd_mlx extension (built only where mlx-c is
# available).
begin
  require "maurograd_mlx"
rescue LoadError
  pattern = File.join(File.expand_path("../../..", __dir__), "ext", "maurograd_mlx", "maurograd_mlx.{bundle,so}")
  candidate = Dir.glob(pattern).first
  raise LoadError, <<~MSG unless candidate
    the MLX backend needs the maurograd_mlx extension, which was not found.
    It needs mlx-c (`brew install mlx-c`). Installed as a gem, reinstall
    maurograd-mlx after installing mlx-c; in a repo checkout, run
    `./bin/build_ext` (looked for #{pattern}).
  MSG

  require candidate
end

module Maurograd
  module Backends
    # MLX backend: arrays live in MLX (Apple's array framework), and run on
    # the Apple Silicon GPU through Metal (or on MLX's CPU device, see
    # Maurograd::MLX.device=).
    #
    # Native arrays are Maurograd::MLX::Array objects. Same interface and
    # semantics as Backends::CPU (the reference implementation, see there for
    # what each method does), except where noted.
    #
    # How it differs from the CPU backend:
    #
    # - MLX is lazy: every operation records a graph node, and computation
    #   only happens when values are needed (item/to_host) or explicitly
    #   evaluated (#eval, which the optimizers call after each step so the
    #   graph never grows past one training step).
    #
    # - Kernels are written here, in Ruby, on top of MLX primitives. The
    #   backward passes of conv2d and maxpool2d come from MLX's own
    #   reverse-mode differentiation (MLX.vjp) of the forward function: the
    #   MLX counterpart of the cuDNN backward routines a CUDA backend would
    #   call. Maurograd's autograd still drives the graph as a whole.
    #
    # - MLX convolutions are channels-last (NHWC), while Maurograd tensors
    #   are NCHW: conv2d transposes at its boundaries.
    #
    # - Random numbers come from MLX's generator, with the backend's own
    #   key (#random_key), which Maurograd.seed! sets and every draw
    #   splits: a draw takes one half and the key becomes the other. So
    #   Dropout masks differ from the CPU backend's even with the same seed
    #   (weight init does not: layers initialize weights on the host, with
    #   the CPU backend's generator). An explicit key, rather than MLX's
    #   global one, is what lets a compiled function draw new numbers at
    #   every call: it takes the key as an input and returns the new one.
    module MLX
      # The maurograd_mlx extension's bindings to mlx-c.
      Lib = Maurograd::MLX

      module_function

      # The backend's name.
      #
      # @return [Symbol] :mlx
      def backend_name
        :mlx
      end

      # --- Conversion ---------------------------------------------------------

      # Whether x is a native array of this backend.
      #
      # @param x [Object]
      # @return [Boolean]
      def native?(x)
        x.is_a?(Lib::Array)
      end

      # Converts host data (see Backends::CPU.from) into a native array:
      # :i32 arrays stay int32 (class labels), everything else becomes
      # float32 (MLX's GPU has no float64).
      #
      # @param x [Numeric, Array, Maurograd::CPU::Array, Numo::NArray]
      # @return [native array]
      def from(x)
        return x if native?(x)

        host = ::Maurograd::CPU.host(x)
        host = ::Maurograd::CPU.cast(host, :f32) if host.dtype == :f64
        Lib.from_binary(host.to_binary, host.dtype, host.shape)
      end

      # (see CPU.to_host)
      def to_host(x)
        ::Maurograd::CPU.from_binary(*Lib.to_binary(x))
      end

      # (see CPU.to_numo)
      def to_numo(x)
        to_host(x).to_numo
      end

      # (see CPU.item)
      def item(x)
        raise ArgumentError, "item needs a one-element array, got shape #{x.shape.inspect}" unless x.size == 1

        to_host(x).item.to_f
      end

      # (see CPU.eval)
      # Forces the computation of the given arrays (nils are ignored).
      def eval(arrays)
        Lib.eval(arrays)
      end

      # (see CPU.eval_async)
      # Schedules the given arrays for computation, without waiting.
      def eval_async(arrays)
        Lib.async_eval(arrays)
      end

      # --- Creation and randomness --------------------------------------------

      # (see CPU.zeros)
      def zeros(shape)
        Lib.zeros(shape)
      end

      # (see CPU.ones)
      def ones(shape)
        Lib.ones(shape)
      end

      # (see CPU.bernoulli)
      def bernoulli(shape, keep_prob)
        Lib.bernoulli(shape, keep_prob, next_random_key)
      end

      # Seeds this backend's random key (#random_key), and MLX's global
      # one.
      #
      # @param n [Integer]
      # @return [void]
      def seed(n)
        Lib.seed(n)
        @random_key = Lib.random_key(n)
      end

      # (see CPU.normal)
      def normal(shape)
        Lib.normal(shape, next_random_key)
      end

      # (see CPU.uniform)
      def uniform(shape)
        Lib.uniform(shape, next_random_key)
      end

      # The key the next draw splits: MLX's uint32 [2] key array, made by
      # #seed, or on first use from Maurograd.initial_seed (a seed given
      # before the backend was loaded), or else from a random seed.
      #
      # @return [Maurograd::MLX::Array]
      def random_key
        @random_key ||= Lib.random_key(Maurograd.initial_seed || (Random.new_seed & 0xFFFF_FFFF_FFFF_FFFF))
      end

      # Sets the key the next draw splits (one of #random_key's earlier
      # values, to draw the same numbers again).
      #
      # @param key [Maurograd::MLX::Array]
      # @return [Maurograd::MLX::Array] key
      def random_key=(key)
        raise TypeError, "a random key is an MLX array, got #{key.class}" unless key.is_a?(Lib::Array)

        @random_key = key
      end

      # Splits the key: returns one half, for a draw, and keeps the other
      # as the key.
      #
      # @return [Maurograd::MLX::Array]
      def next_random_key
        @random_key, key = Lib.random_split(random_key)
        key
      end

      # --- Shape --------------------------------------------------------------

      # (see CPU.reshape)
      def reshape(x, *shape)
        Lib.reshape(x, shape)
      end

      # (see CPU.transpose)
      def transpose(x, *axes)
        Lib.transpose(x, axes)
      end

      # (see CPU.slice)
      def slice(x, axis, start, stop)
        first = Array.new(x.shape.length, 0)
        last = x.shape.dup
        first[axis] = start
        last[axis] = stop
        Lib.slice(x, first, last, Array.new(x.shape.length, 1))
      end

      # (see CPU.pad)
      def pad(x, axis, before, after)
        Lib.pad(x, [axis], [before], [after], 0.0)
      end

      # (see CPU.concat)
      def concat(arrays, axis)
        Lib.concatenate(arrays, axis)
      end

      # --- Reductions ---------------------------------------------------------

      # (see CPU.sum)
      def sum(x, axis: nil, keepdims: false)
        Lib.sum(x, axis, keepdims)
      end

      # (see CPU.mean)
      def mean(x, axis: nil, keepdims: false)
        Lib.mean(x, axis, keepdims)
      end

      # (see CPU.max)
      def max(x, axis: nil, keepdims: false)
        Lib.max(x, axis, keepdims)
      end

      # --- Elementwise math ---------------------------------------------------

      # (see CPU.exp)
      def exp(x)
        Lib.exp(x)
      end

      # (see CPU.log)
      def log(x)
        Lib.log(x)
      end

      # (see CPU.sqrt)
      def sqrt(x)
        Lib.sqrt(x)
      end

      # (see CPU.log1p)
      def log1p(x)
        Lib.log1p(x)
      end

      # (see CPU.sin)
      def sin(x)
        Lib.sin(x)
      end

      # (see CPU.cos)
      def cos(x)
        Lib.cos(x)
      end

      # (see CPU.abs)
      def abs(x)
        Lib.abs(x)
      end

      # (see CPU.maximum)
      def maximum(a, b)
        Lib.maximum(a, b)
      end

      # (see CPU.minimum)
      def minimum(a, b)
        Lib.minimum(a, b)
      end

      # (see CPU.greater)
      def greater(a, b)
        Lib.greater(a, b)
      end

      # (see CPU.greater_equal)
      def greater_equal(a, b)
        Lib.greater_equal(a, b)
      end

      # (see CPU.all_finite?)
      def all_finite?(x)
        ::Maurograd::CPU.all_finite?(to_host(x))
      end

      # --- Linear algebra -----------------------------------------------------

      # (see CPU.matmul)
      def matmul(a, b)
        Lib.matmul(a, b)
      end

      # (see CPU.solve)
      # Linear algebra: MLX runs it on the CPU (LAPACK) even when the
      # device is the GPU; the results are used by GPU ops without a copy.
      def solve(a, b)
        Lib.solve(a, b)
      end

      # (see CPU.inv)
      def inv(a)
        Lib.inv(a)
      end

      # (see CPU.logdet)
      def logdet(a)
        Lib.logdet(a)
      end

      # --- Losses support -----------------------------------------------------

      # (see CPU.one_hot)
      def one_hot(indices, num_classes)
        return lowered_one_hot(indices, num_classes) if lowering?

        # Range check on the host: MLX can't raise from inside a kernel.
        idx = native?(indices) ? to_host(indices).to_a.flatten : indices.to_a.flatten
        if idx.any? { |i| i.negative? || i >= num_classes }
          raise ArgumentError, "class index out of range for C=#{num_classes}"
        end

        Lib.one_hot(indices, num_classes)
      end

      # one_hot in a function MLX is tracing (see Compiled): no check on
      # the host; with checks on, a flag of indices out of range.
      def lowered_one_hot(indices, num_classes)
        if @lowering.is_a?(::Array)
          out = Kernels.cast(Lib.greater_equal(indices, num_classes), :f32) + Kernels.cast(Lib.greater(-indices, 0), :f32)
          @lowering << [Lib.max(out, nil, false), "class index out of range for C=#{num_classes}"]
        end
        Lib.one_hot(indices, num_classes)
      end
      private_class_method :lowered_one_hot

      # --- Fused NN kernels ---------------------------------------------------

      # Max pooling for the kernel table (Kernels): [y, what its gradient needs].
      # Same semantics as the CPU backend: zero padding, and on ties the
      # gradient goes to the first maximum of the window only. (MLX's own
      # vjp of max would split a tied window's gradient equally among the
      # tied elements, and MNIST's flat backgrounds produce plenty of
      # positive ties.) In both paths below, a first-maximum mask (see
      # first_max_mask) routes dout to the winning element.
      def maxpool2d_forward(x, kh, kw, stride, padding)
        n, c, h, w = x.shape
        if tiling_pool?(h, w, kh, kw, stride, padding)
          # Non-overlapping windows that tile the input exactly (the common
          # case, e.g. 2x2 with stride 2): the windows are just a reshape +
          # transpose of x, [N,C,OH,KH,OW,KW] -> [N,C,OH,OW,KH*KW].
          oh = h / kh
          ow = w / kw
          tiles = reshape(transpose(reshape(x, n, c, oh, kh, ow, kw), 0, 1, 2, 4, 3, 5), n, c, oh, ow, kh * kw)
          y = Lib.max(tiles, [4], true)
          return [reshape(y, n, c, oh, ow), {tiles: tiles, max: y, shape: [n, c, h, w], kh: kh, kw: kw}]
        end

        windows = pool_windows(x, kh, kw, stride, padding)
        y = Lib.max(windows, [0], true)
        [reshape(y, *y.shape[1..]), {x: x, windows: windows, max: y, kh: kh, kw: kw, stride: stride, padding: padding}]
      end

      # The gradient of max pooling, from maxpool2d_forward's context.
      def maxpool2d_backward(ctx, dout)
        k = ctx[:kh] * ctx[:kw]

        if ctx[:tiles]
          # Mask the tiles, then undo the forward reshape + transpose: no
          # scatter needed, since every input element is in exactly one tile.
          n, c, h, w = ctx[:shape]
          oh = h / ctx[:kh]
          ow = w / ctx[:kw]
          mask = first_max_mask(ctx[:tiles], ctx[:max], reshape(Lib.arange(k), k), 4)
          dtiles = mask * reshape(dout, n, c, oh, ow, 1)
          untiled = transpose(reshape(dtiles, n, c, oh, ow, ctx[:kh], ctx[:kw]), 0, 1, 2, 4, 3, 5)
          return reshape(untiled, n, c, h, w)
        end

        # General case (overlapping windows, padding): windows [K,N,C,OH,OW]
        # come from strided slices, so the vjp of that (linear) extraction
        # scatters the masked gradient back into the input. Correct, but MLX
        # builds a full-size update per window offset, so it is much slower.
        mask = first_max_mask(ctx[:windows], ctx[:max], reshape(Lib.arange(k), k, 1, 1, 1, 1), 0)
        dx, = Lib.vjp([ctx[:x]], [mask * dout]) do |x|
          [pool_windows(x, ctx[:kh], ctx[:kw], ctx[:stride], ctx[:padding])]
        end
        dx
      end

      # Float mask with a 1 at the FIRST maximum of each window, given the
      # windows, their max along `axis` (keepdims) and the window-offset
      # index k along that axis (shaped to broadcast). Every maximum gets weight K - k,
      # so the first one has the largest, and comparing the weights with
      # their max keeps exactly that one. This avoids MLX's argmax, which
      # was ~100x slower than max on these shapes (39 ms vs 0.4 ms for a
      # [512, 6, 14, 14, 4] tensor on an M5).
      #
      # @param windows [native array]
      # @param max [native array] their maximum along axis, keepdims
      # @param offsets [native array] 0...K along axis, shaped to broadcast
      # @param axis [Integer] the window offsets' axis
      # @return [native array] float32, of the windows' shape
      def first_max_mask(windows, max, offsets, axis)
        k = offsets.size
        weights = Lib.equal(windows, max) * (k - offsets)
        Lib.equal(weights, Lib.max(weights, [axis], true))
      end

      # Whether the pooling windows tile the input exactly: no padding, a
      # stride equal to the kernel, and sizes divisible by it.
      #
      # @param h [Integer] the input's height
      # @param w [Integer] the input's width
      # @param kh [Integer]
      # @param kw [Integer]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [Boolean]
      def tiling_pool?(h, w, kh, kw, stride, padding)
        padding.zero? && stride == kh && stride == kw && (h % kh).zero? && (w % kw).zero?
      end

      # Group normalization for the kernel table (Kernels): [y, what its gradient
      # needs].
      # The same math as the CPU kernel, on [N, groups, K] views.
      def group_norm_forward(x, gamma, beta, groups, eps)
        n, c = x.shape
        rows = reshape(x, n, groups, x.size / (n * groups))
        mu = Lib.mean(rows, [2], true)
        centered = rows - mu
        inv_std = 1.0 / sqrt(Lib.mean(centered * centered, [2], true) + eps)
        x_hat = reshape(centered * inv_std, *x.shape)
        affine = [1, c] + [1] * (x.shape.size - 2)
        y = gamma ? x_hat * reshape(gamma, *affine) : x_hat
        y += reshape(beta, *affine) if beta
        [y, {x_hat: x_hat, inv_std: inv_std, gamma: gamma, groups: groups}]
      end

      # [dx, dgamma, dbeta] of group normalization, from its context.
      def group_norm_backward(ctx, dout)
        x_hat = ctx[:x_hat]
        shape = dout.shape
        n, c = shape
        groups = ctx[:groups]
        k = dout.size / (n * groups)
        axes = [0] + (2...shape.size).to_a
        dgamma = dbeta = nil
        dxhat = dout
        if ctx[:gamma]
          dgamma = sum(dout * x_hat, axis: axes)
          dbeta = sum(dout, axis: axes)
          dxhat = dout * reshape(ctx[:gamma], *([1, c] + [1] * (shape.size - 2)))
        end
        d = reshape(dxhat, n, groups, k)
        h = reshape(x_hat, n, groups, k)
        dx = (ctx[:inv_std] / k.to_f) * ((d * k.to_f) - Lib.sum(d, [2], true) - (h * Lib.sum(d * h, [2], true)))
        [reshape(dx, *shape), dgamma, dbeta]
      end

      # The statistics of a batch x [N, C, H, W] over N, H and W: the mean
      # and the variance batchnorm2d normalizes with, [1, C, 1, 1], then
      # those its running statistics are updated with, [C]: the same mean,
      # and the unbiased variance. Both variances come from one sum.
      #
      # @param x [native array] [N, C, H, W]
      # @return [Array<native array>] [mean, variance, mean [C], unbiased variance [C]]
      def batch_statistics(x)
        n, c, h, w = x.shape
        axes = [0, 2, 3]
        count = n * h * w
        mean = Lib.mean(x, axes, true)
        # d * d, not d**2: MLX computes pow differently in compiled
        # functions (see Compiled), while a product is exact in both.
        d = x - mean
        squares = Lib.sum(d * d, axes, true)
        # (Times 1 / count, as Lib.mean does, for the same bits.)
        [mean, squares * (1.0 / count), reshape(mean, c), reshape(squares * (1.0 / [count - 1, 1].max), c)]
      end

      # Batch normalization for the kernel table (with the batch's
      # statistics if mean is nil): [y, context, mean, variance], the last
      # two those given, or the batch's for the running statistics (the
      # variance unbiased: see .batch_statistics).
      def batchnorm2d_forward(x, mean, var, gamma, beta, eps)
        c = x.shape[1]
        if mean.nil?
          mu, var4, mean, var = batch_statistics(x)
        else
          mu = reshape(mean, 1, c, 1, 1)
          var4 = reshape(var, 1, c, 1, 1)
        end

        inv_std = 1.0 / sqrt(var4 + eps)
        x_hat = (x - mu) * inv_std
        g = gamma ? reshape(gamma, 1, c, 1, 1) : nil
        y = g ? x_hat * g : x_hat
        y += reshape(beta, 1, c, 1, 1) if beta

        [y, {x_hat: x_hat, inv_std: inv_std, gamma: g}, mean, var]
      end

      # [dx, dgamma, dbeta] of batch normalization, from its context, with
      # the same compact formulas as the CPU's C kernel.
      def batchnorm2d_backward(ctx, dout, training:)
        x_hat = ctx[:x_hat]
        axes = [0, 2, 3]
        dgamma = sum(dout * x_hat, axis: axes)
        dbeta = sum(dout, axis: axes)

        k = ctx[:gamma] ? ctx[:gamma] * ctx[:inv_std] : ctx[:inv_std]
        dx = if training
          n, _c, h, w = dout.shape
          m = (n * h * w).to_f
          (k / m) * ((m * dout) - sum(dout, axis: axes, keepdims: true) -
                     (x_hat * sum(dout * x_hat, axis: axes, keepdims: true)))
        else
          k * dout
        end

        [dx, dgamma, dbeta]
      end

      # --- Helpers ------------------------------------------------------------

      # NCHW transposed convolution on top of MLX's channels-last one.
      #
      # @param x [native array] [N, Cin, H, W]
      # @param w [native array] [Cin, Cout, Kh, Kw]
      # @param stride [Integer]
      # @param padding [Integer]
      # @param output_padding [Integer, Array<Integer>] the same along H and W, or [along H, along W]
      # @return [native array] [N, Cout, OH, OW]
      def conv_transpose2d_nchw(x, w, stride, padding, output_padding)
        x_nhwc = transpose(x, 0, 2, 3, 1)
        w_mlx = transpose(w, 1, 2, 3, 0)
        transpose(Lib.conv_transpose2d(x_nhwc, w_mlx, stride, padding, output_padding), 0, 3, 1, 2)
      end

      # NCHW convolution on top of MLX's channels-last conv2d.
      #
      # @param x [native array] [N, C, H, W]
      # @param w [native array] [Cout, C, KH, KW]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [native array] [N, Cout, OH, OW]
      def conv2d_nchw(x, w, stride, padding)
        x_nhwc = transpose(x, 0, 2, 3, 1)
        w_ohwi = transpose(w, 0, 2, 3, 1)
        transpose(Lib.conv2d(x_nhwc, w_ohwi, stride, padding), 0, 3, 1, 2)
      end

      # The kh*kw strided slices of the (zero-padded) input, one per window
      # offset, stacked into [K, N, C, OH, OW]: slice k holds, for every output
      # position, the element at offset k of its window. Max pooling is their
      # elementwise max.
      #
      # @param x [native array] [N, C, H, W]
      # @param kh [Integer]
      # @param kw [Integer]
      # @param stride [Integer]
      # @param padding [Integer]
      # @return [native array] [K, N, C, OH, OW]
      def pool_windows(x, kh, kw, stride, padding)
        n, c, h, w = x.shape
        if padding.positive?
          x = Lib.pad(x, [2, 3], [padding, padding], [padding, padding], 0.0)
          h += 2 * padding
          w += 2 * padding
        end
        oh = (h - kh) / stride + 1
        ow = (w - kw) / stride + 1

        windows = []
        kh.times do |ky|
          kw.times do |kx|
            windows << Lib.slice(
              x, [0, 0, ky, kx],
              [n, c, ky + stride * (oh - 1) + 1, kx + stride * (ow - 1) + 1],
              [1, 1, stride, stride]
            )
          end
        end
        Lib.stack(windows)
      end
    end

    module MLX
      # The MLX backend's IR kernels (see CPU::Kernels for the contract).
      # MLX arrays here are float32 or int32: f64 functions do not run on
      # MLX.
      module Kernels
        # The IR dtype of each MLX dtype.
        IR_DTYPES = {float32: :f32, int32: :i32}.freeze

        # The MLX dtype of each IR dtype MLX supports.
        MLX_DTYPES = IR_DTYPES.invert.freeze

        module_function

        # --- Unary --------------------------------------------------------------

        # (see CPU::Kernels.neg)
        def neg(x) = -x

        # (see CPU::Kernels.abs)
        def abs(x) = Lib.abs(x)

        # (see CPU::Kernels.exp)
        def exp(x) = Lib.exp(x)

        # (see CPU::Kernels.log)
        def log(x) = Lib.log(x)

        # (see CPU::Kernels.log1p)
        def log1p(x) = Lib.log1p(x)

        # (see CPU::Kernels.sin)
        def sin(x) = Lib.sin(x)

        # (see CPU::Kernels.cos)
        def cos(x) = Lib.cos(x)

        # (see CPU::Kernels.sqrt)
        def sqrt(x) = Lib.sqrt(x)

        # (see CPU::Kernels.tanh)
        def tanh(x) = Lib.tanh(x)

        # (see CPU::Kernels.logistic)
        def logistic(x) = Lib.sigmoid(x)

        # (see CPU::Kernels.pow)
        def pow(x, exponent) = x**exponent

        # (see CPU::Kernels.tanh_grad)
        def tanh_grad(g, y) = g * (1.0 - (y * y))

        # (see CPU::Kernels.logistic_grad)
        def logistic_grad(g, y) = g * (y * (1.0 - y))

        # --- Binary (broadcasting) ----------------------------------------------

        # (see CPU::Kernels.add)
        def add(a, b) = a + b

        # (see CPU::Kernels.sub)
        def sub(a, b) = a - b

        # (see CPU::Kernels.mul)
        def mul(a, b) = a * b

        # (see CPU::Kernels.div)
        def div(a, b) = a / b

        # (see CPU::Kernels.maximum)
        def maximum(a, b) = Lib.maximum(a, b)

        # (see CPU::Kernels.minimum)
        def minimum(a, b) = Lib.minimum(a, b)

        # (see CPU::Kernels.greater)
        def greater(a, b) = comparison(:greater, a, b)

        # (see CPU::Kernels.greater_equal)
        def greater_equal(a, b) = comparison(:greater_equal, a, b)

        # --- Reductions ---------------------------------------------------------

        # (see CPU::Kernels.reduce_sum)
        def reduce_sum(x, axes, keepdims) = axes.empty? ? x : Lib.sum(x, axes, keepdims)

        # (see CPU::Kernels.reduce_max)
        def reduce_max(x, axes, keepdims) = axes.empty? ? x : Lib.max(x, axes, keepdims)

        # --- Shape --------------------------------------------------------------

        # (see CPU::Kernels.reshape)
        def reshape(x, shape) = Lib.reshape(x, shape)

        # (see CPU::Kernels.transpose)
        def transpose(x, perm) = Lib.transpose(x, perm)

        # (see CPU::Kernels.broadcast_to)
        def broadcast_to(x, shape) = Lib.broadcast_to(x, shape)

        # (see CPU::Kernels.slice)
        def slice(x, axis, start, stop) = MLX.slice(x, axis, start, stop)

        # (see CPU::Kernels.pad)
        def pad(x, axis, before, after) = MLX.pad(x, axis, before, after)

        # (see CPU::Kernels.concat)
        def concat(xs, axis) = MLX.concat(xs, axis)

        # --- Linear algebra -----------------------------------------------------

        # (see CPU::Kernels.matmul)
        def matmul(a, b, transpose_a, transpose_b)
          Lib.matmul(transpose_a ? Lib.transpose(a, [1, 0]) : a, transpose_b ? Lib.transpose(b, [1, 0]) : b)
        end

        # (see CPU::Kernels.solve)
        def solve(a, b) = MLX.solve(a, b)

        # (see CPU::Kernels.inv)
        def inv(a) = MLX.inv(a)

        # (see CPU::Kernels.logdet)
        def logdet(a) = MLX.logdet(a)

        # --- Convolution and pooling --------------------------------------------

        # (see CPU::Kernels.conv2d)
        def conv2d(x, w, stride, padding) = MLX.conv2d_nchw(x, w, stride, padding)

        # (see CPU::Kernels.conv_transpose2d)
        def conv_transpose2d(x, w, stride, padding, output_padding)
          MLX.conv_transpose2d_nchw(x, w, stride, padding, output_padding)
        end

        # (see CPU::Kernels.conv2d_weight_grad)
        # Through MLX's vjp of the convolution, whose weight gradient does
        # not depend on the weight's values: zeros stand in for it.
        def conv2d_weight_grad(x, g, kernel, stride, padding)
          w = Lib.zeros([g.shape[1], x.shape[1], *kernel])
          _, dw = Lib.vjp([x, w], [g]) { |xx, ww| [MLX.conv2d_nchw(xx, ww, stride, padding)] }
          dw
        end

        # (see CPU::Kernels.maxpool2d)
        def maxpool2d(x, kernel, stride, padding) = MLX.maxpool2d_forward(x, *kernel, stride, padding).first

        # (see CPU::Kernels.batchnorm2d)
        def batchnorm2d(x, gamma, beta, eps) = MLX.batchnorm2d_forward(x, nil, nil, gamma, beta, eps).first

        # (see CPU::Kernels.batchnorm2d_saving)
        def batchnorm2d_saving(x, gamma, beta, eps)
          y, ctx, mean, var = MLX.batchnorm2d_forward(x, nil, nil, gamma, beta, eps)
          [y, {x: x, gamma: gamma, eps: eps, ctx: ctx, mean: mean, var: var}]
        end

        # (see CPU::Kernels.batchnorm2d_grad)
        def batchnorm2d_grad(g, x, gamma, eps)
          MLX.batchnorm2d_backward(MLX.batchnorm2d_forward(x, nil, nil, gamma, nil, eps)[1], g, training: true)
        end

        # (see CPU::Kernels.batchnorm2d_grad_using)
        def batchnorm2d_grad_using(saved, g, x, gamma, eps)
          return nil unless saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:eps] == eps

          MLX.batchnorm2d_backward(saved[:ctx], g, training: true)
        end

        # (see CPU::Kernels.batchnorm2d_statistics)
        def batchnorm2d_statistics(x) = MLX.batch_statistics(x).last(2)

        # (see CPU::Kernels.batchnorm2d_statistics_using)
        def batchnorm2d_statistics_using(saved, x)
          return nil unless saved[:x].equal?(x)

          saved.values_at(:mean, :var)
        end

        # (see CPU::Kernels.group_norm)
        def group_norm(x, gamma, beta, groups, eps) = MLX.group_norm_forward(x, gamma, beta, groups, eps).first

        # (see CPU::Kernels.group_norm_saving)
        def group_norm_saving(x, gamma, beta, groups, eps)
          y, ctx = MLX.group_norm_forward(x, gamma, beta, groups, eps)
          [y, {x: x, gamma: gamma, groups: groups, eps: eps, ctx: ctx}]
        end

        # (see CPU::Kernels.group_norm_grad)
        def group_norm_grad(g, x, gamma, groups, eps)
          MLX.group_norm_backward(MLX.group_norm_forward(x, gamma, nil, groups, eps)[1], g)
        end

        # (see CPU::Kernels.group_norm_grad_using)
        def group_norm_grad_using(saved, g, x, gamma, groups, eps)
          same = saved[:x].equal?(x) && saved[:gamma].equal?(gamma) && saved[:groups] == groups && saved[:eps] == eps
          return nil unless same

          MLX.group_norm_backward(saved[:ctx], g)
        end

        # (see CPU::Kernels.maxpool2d_saving): the windows and their maxima.
        def maxpool2d_saving(x, kernel, stride, padding)
          y, ctx = MLX.maxpool2d_forward(x, *kernel, stride, padding)
          [y, {x: x, kernel: kernel, stride: stride, padding: padding, ctx: ctx}]
        end

        # (see CPU::Kernels.maxpool2d_grad)
        def maxpool2d_grad(g, x, kernel, stride, padding)
          MLX.maxpool2d_backward(MLX.maxpool2d_forward(x, *kernel, stride, padding).last, g)
        end

        # (see CPU::Kernels.maxpool2d_grad_using)
        def maxpool2d_grad_using(saved, g, x, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          MLX.maxpool2d_backward(saved[:ctx], g)
        end

        # --- Creation -----------------------------------------------------------

        # (see CPU::Kernels.constant)
        def constant(value, dtype) = MLX.from(CPU::Kernels.constant(value, supported(dtype)))

        # (see CPU::Kernels.one_hot)
        def one_hot(indices, num_classes, dtype)
          flat = MLX.one_hot(Lib.reshape(indices, [indices.size]), num_classes)
          cast(Lib.reshape(flat, [*indices.shape, num_classes]), dtype)
        end

        # (see CPU::Kernels.cast)
        def cast(x, dtype) = Lib.astype(x, MLX_DTYPES.fetch(supported(dtype)))

        # --- Random (MLX's generator, the backend's key: see MLX.random_key) ----
        # (In a lowered function, the draws made before it runs: see Compiled.)

        # (see CPU::Kernels.random_normal)
        def random_normal(shape, dtype) = MLX.lowering? ? MLX.lowered_draw : MLX.normal(shape.tap { supported(dtype) })

        # (see CPU::Kernels.random_uniform)
        def random_uniform(shape, dtype) = MLX.lowering? ? MLX.lowered_draw : MLX.uniform(shape.tap { supported(dtype) })

        # (see CPU::Kernels.random_bernoulli)
        def random_bernoulli(shape, p, dtype) = MLX.lowering? ? MLX.lowered_draw : MLX.bernoulli(shape.tap { supported(dtype) }, p)

        # A comparison: MLX gives float32 0/1, cast back to the operands'
        # dtype.
        #
        # @private
        def self.comparison(name, a, b)
          result = Lib.public_send(name, a, b)
          (a.dtype == :float32) ? result : Lib.astype(result, a.dtype)
        end
        private_class_method :comparison

        # @return [Symbol] dtype, if MLX supports it
        # @raise [NotImplementedError] for f64
        # @private
        def self.supported(dtype)
          raise NotImplementedError, "MLX kernels support f32 and i32, not #{dtype}" unless MLX_DTYPES.key?(dtype)

          dtype
        end
        private_class_method :supported
      end

      module_function

      # (see CPU.ir_kernels)
      def ir_kernels = Kernels

      # (see CPU.ir_dtype)
      def ir_dtype(x) = Kernels::IR_DTYPES[x.dtype]
    end

    register(:mlx, MLX)
  end
end

module Maurograd
  # The maurograd_mlx extension: a thin binding to mlx-c, which the MLX
  # backend (Backends::MLX) is built on.
  module MLX
    # One MLX array (defined by the extension), with conversions to host
    # data.
    class Array
      # The values in host memory, as a CPU array (evaluating them).
      #
      # @return [Maurograd::CPU::Array] f32 or i32
      def to_host = Backends::MLX.to_host(self)

      # A Numo copy of the values (needs Numo loaded).
      #
      # @return [Numo::NArray]
      # @raise [LoadError] if Numo isn't loaded
      def to_numo = to_host.to_numo
    end
  end
end

require_relative "mlx_compiled"
