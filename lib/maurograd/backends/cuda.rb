# Plain requires, not require_relative: installed as a gem, this file is in
# maurograd-cuda while the rest is in maurograd.
require "maurograd/backends"
require "maurograd/cpu_array"
require "maurograd/codegen/c_compiler"
require "maurograd/codegen/kernel"
require "maurograd/codegen/expressions"
require "maurograd/ir"
require "maurograd/codegen/partitioner"
require "maurograd/codegen/fused_executor"

# Load the optional maurograd_cuda extension (built only where the CUDA
# toolkit is installed).
begin
  require "maurograd_cuda"
rescue LoadError
  candidate = File.join(File.expand_path("../../..", __dir__), "ext", "maurograd_cuda", "maurograd_cuda.so")
  raise LoadError, <<~MSG unless File.exist?(candidate)
    the CUDA backend needs the maurograd_cuda extension, which was not found.
    It needs the CUDA toolkit (set CUDA_HOME if it isn't in /usr/local/cuda).
    Installed as a gem, reinstall maurograd-cuda after installing the
    toolkit; in a repo checkout, run `./bin/build_ext` (looked for #{candidate}).
  MSG

  require candidate
end
raise LoadError, "the CUDA backend found no NVIDIA GPU (does nvidia-smi list one?)" if Maurograd::CUDA.device_count.zero?

require "maurograd/cuda/emitter"
require "maurograd/cuda/compiler"
require "maurograd/cuda/ops"
require "maurograd/cuda/normalization"
require "maurograd/cuda/fusion"
require "maurograd/cuda/fused_executor"

module Maurograd
  # The maurograd_cuda extension: arrays in GPU memory, and compiling and
  # launching kernels; with the generated kernels themselves (CUDA::Ops).
  # The CUDA backend (Backends::CUDA) is built on it.
  module CUDA
    # An N-dimensional array of :f32, :f64 or :i32 values in GPU memory:
    # like Maurograd::CPU::Array, an immutable view (shape, strides,
    # offset) of storage it may share with other views.
    #
    # Arithmetic (+ - * / ** and unary minus) broadcasts, and takes Ruby
    # numbers on either side. It is asynchronous: operations are queued on
    # the GPU, and only reading values back (#to_host, #to_a, #item, #==)
    # waits for them.
    class Array
      # @param other [CUDA::Array, Numeric]
      # @return [CUDA::Array] self + other, broadcasting
      def +(other) = arithmetic(:add, other)

      # @param other [CUDA::Array, Numeric]
      # @return [CUDA::Array] self - other, broadcasting
      def -(other) = arithmetic(:sub, other)

      # @param other [CUDA::Array, Numeric]
      # @return [CUDA::Array] self * other, broadcasting
      def *(other) = arithmetic(:mul, other)

      # @param other [CUDA::Array, Numeric]
      # @return [CUDA::Array] self / other, broadcasting
      def /(other) = arithmetic(:div, other)

      # @param other [Numeric] the exponent
      # @return [CUDA::Array] self ** other
      # @raise [TypeError] for an exponent that isn't a number
      def **(other)
        raise TypeError, "** takes a number, got #{other.class}" unless other.is_a?(Numeric)

        Ops.pow(self, other)
      end

      # @return [CUDA::Array] -self
      def -@ = Ops.unary(:neg, self)

      # Lets a Ruby number come first: 2.0 - a.
      #
      # @param other [Numeric]
      # @return [::Array(CUDA::Array, CUDA::Array)] [other as a 0-d array of this dtype, self]
      def coerce(other) = [CUDA.full([], other, dtype), self]

      # The values in host memory, as a CPU array.
      #
      # @return [Maurograd::CPU::Array]
      def to_host = Maurograd::CPU.from_binary(Ops.contiguous(self).to_binary, dtype, shape)

      # @return [::Array, Numeric] the values as nested Ruby Arrays (a
      #   number for a 0-d array)
      def to_a = to_host.to_a

      # The single value of a one-element array.
      #
      # @return [Numeric]
      # @raise [ArgumentError] if the array has another number of elements
      def item
        raise ArgumentError, "item needs a one-element array, got shape #{shape.inspect}" unless size == 1

        to_host.item
      end

      # Whole-array equality: same dtype, shape and values.
      #
      # @param other [Object]
      # @return [Boolean]
      def ==(other) = other.is_a?(CUDA::Array) && other.dtype == dtype && other.shape == shape && other.to_host == to_host

      # A Numo copy of the values (needs Numo loaded).
      #
      # @return [Numo::NArray]
      # @raise [LoadError] if Numo isn't loaded
      def to_numo = to_host.to_numo

      # The array itself: arrays are never changed (see CPU::Array#dup).
      #
      # @return [CUDA::Array] self
      def dup = self

      # The array itself (see #dup).
      #
      # @param freeze [Boolean, nil] ignored
      # @return [CUDA::Array] self
      def clone(freeze: nil) = self

      # A short description: dtype, shape and the values (elided when
      # there are many).
      #
      # @return [String]
      def inspect
        values = (size <= 64) ? to_a.inspect : "[#{size} values]"
        "#<#{self.class.name} #{dtype}[#{shape.join(",")}] #{values}>"
      end

      alias_method :to_s, :inspect

      private

      def arithmetic(op, other) = other.is_a?(Numeric) ? Ops.scalar(op, self, other) : Ops.binary(op, self, other)
    end
  end

  module Backends
    # CUDA backend: arrays in the memory of an NVIDIA GPU (the first one;
    # CUDA_VISIBLE_DEVICES chooses which that is), and kernels generated as
    # CUDA C++ and compiled at runtime (Maurograd::CUDA).
    #
    # Native arrays are Maurograd::CUDA::Array objects. Same interface and
    # semantics as Backends::CPU (the reference implementation, see there
    # for what each method does), except that:
    #
    # - Convolutions need cuDNN, which the CUDA toolkit doesn't include:
    #   where the extension was built without it, they raise
    #   NotImplementedError.
    #
    # - Matrix products are cuBLAS's, solve, inv and logdet cuSOLVER's, and
    #   convolutions cuDNN's, which add in another order than the CPU's:
    #   results differ in the last bits.
    #
    # - solve, inv and logdet of a matrix with NaNs or infinities are NaN
    #   throughout; some of the CPU's elements can be finite.
    #
    # - Operations are queued, in order, and Ruby goes on without waiting
    #   for them: only reading values back (item, to_host) does, and solve,
    #   inv, logdet and one_hot, which check values. An error on the GPU is
    #   raised there. In compiled code one_hot (so the cross-entropy loss)
    #   doesn't check its class indices, nor wait: one out of range gives a
    #   row of zeros. With MAUROGRAD_CHECK=1 it raises, as in eager mode.
    #
    # - exp, log, log1p, tanh, sin, cos and pow are CUDA's, and differ from
    #   the CPU's in the last bits.
    #
    # Random numbers are drawn on the host, from the CPU backend's
    # generator (Maurograd::CPU.generator), and copied: a seed gives the
    # same values on both backends.
    module CUDA
      # The extension's functions.
      Lib = Maurograd::CUDA

      # The generated kernels.
      Ops = Maurograd::CUDA::Ops

      module_function

      # The backend's name.
      #
      # @return [Symbol] :cuda
      def backend_name
        :cuda
      end

      # --- Conversion ---------------------------------------------------------

      # Whether x is a native array of this backend.
      #
      # @param x [Object]
      # @return [Boolean]
      def native?(x)
        x.is_a?(Lib::Array)
      end

      # Copies host data (see Backends::CPU.from) to the GPU, keeping its
      # dtype.
      #
      # @param x [Numeric, Array, Maurograd::CPU::Array, Numo::NArray, native array of another backend]
      # @return [Maurograd::CUDA::Array]
      def from(x)
        return x if native?(x)

        host = ::Maurograd::CPU.host(x)
        Lib.from_binary(host.to_binary, host.dtype, host.shape)
      end

      # (see CPU.to_host)
      def to_host(x)
        x.to_host
      end

      # (see CPU.to_numo)
      def to_numo(x)
        x.to_numo
      end

      # (see CPU.item)
      def item(x)
        x.item.to_f
      end

      # (see CPU.eval)
      # A no-op: every operation is already queued on the GPU.
      def eval(arrays)
        nil
      end

      # (see CPU.eval_async)
      def eval_async(arrays)
        nil
      end

      # --- Creation and randomness --------------------------------------------

      # (see CPU.zeros)
      def zeros(shape)
        Lib.full(shape, 0, :f32)
      end

      # (see CPU.ones)
      def ones(shape)
        Lib.full(shape, 1, :f32)
      end

      # (see CPU.bernoulli)
      def bernoulli(shape, keep_prob)
        from(generator.bernoulli(shape, keep_prob, :f32))
      end

      # (see CPU.seed)
      def seed(n)
        generator.seed(n)
      end

      # (see CPU.normal)
      def normal(shape)
        from(generator.normal(shape, :f32))
      end

      # (see CPU.uniform)
      def uniform(shape)
        from(generator.uniform(shape, :f32))
      end

      # The generator the backend draws from: the CPU backend's.
      #
      # @return [Maurograd::CPU::Generator]
      def generator
        ::Maurograd::CPU.generator
      end

      # --- Shape --------------------------------------------------------------

      # (see CPU.reshape)
      def reshape(x, *shape)
        Kernels.reshape(x, shape)
      end

      # (see CPU.transpose)
      def transpose(x, *axes)
        Lib.transpose(x, axes)
      end

      # (see CPU.slice)
      def slice(x, axis, start, stop)
        Lib.slice(x, axis, start, stop)
      end

      # (see CPU.pad)
      def pad(x, axis, before, after)
        raise ArgumentError, "pad: before and after must be >= 0" if before.negative? || after.negative?

        shape = x.shape
        size = shape.fetch(axis)
        shape[axis] = before + size + after
        y = Lib.full(shape, 0, x.dtype)
        Ops.copy_into(Lib.slice(y, axis, before, before + size), x)
        y
      end

      # (see CPU.concat)
      def concat(arrays, axis)
        first = arrays.first or raise ArgumentError, "concat: no arrays"
        shape = first.shape
        rest = shape.dup.tap { |s| s[axis] = nil }
        arrays.each do |x|
          next if x.dtype == first.dtype && x.shape.tap { |s| s[axis] = nil } == rest

          raise ArgumentError, "concat: arrays differ in dtype, or in shape off axis #{axis}"
        end
        shape[axis] = arrays.sum { |x| x.shape[axis] }
        y = Lib.full(shape, 0, first.dtype)
        at = 0
        arrays.each do |x|
          stop = at + x.shape[axis]
          Ops.copy_into(Lib.slice(y, axis, at, stop), x)
          at = stop
        end
        y
      end

      # --- Reductions ---------------------------------------------------------

      # (see CPU.sum)
      def sum(x, axis: nil, keepdims: false)
        Ops.reduce(:reduce_sum, float(x), axes(x, axis), keepdims)
      end

      # (see CPU.mean)
      def mean(x, axis: nil, keepdims: false)
        axes = axes(x, axis)
        count = axes.reduce(1) { |n, a| n * x.shape[a] }
        sum(x, axis: axes, keepdims: keepdims) / count
      end

      # (see CPU.max)
      def max(x, axis: nil, keepdims: false)
        Ops.reduce(:reduce_max, float(x), axes(x, axis), keepdims)
      end

      # --- Elementwise math ---------------------------------------------------

      # (see CPU.exp)
      def exp(x)
        Ops.unary(:exp, x)
      end

      # (see CPU.log)
      def log(x)
        Ops.unary(:log, x)
      end

      # (see CPU.sqrt)
      def sqrt(x)
        Ops.unary(:sqrt, x)
      end

      # (see CPU.log1p)
      def log1p(x)
        Ops.unary(:log1p, x)
      end

      # (see CPU.sin)
      def sin(x)
        Ops.unary(:sin, x)
      end

      # (see CPU.cos)
      def cos(x)
        Ops.unary(:cos, x)
      end

      # (see CPU.abs)
      def abs(x)
        Ops.unary(:abs, x)
      end

      # (see CPU.maximum)
      def maximum(a, b)
        elementwise(:maximum, a, b)
      end

      # (see CPU.minimum)
      def minimum(a, b)
        elementwise(:minimum, a, b)
      end

      # (see CPU.greater)
      def greater(a, b)
        float(elementwise(:greater, a, b))
      end

      # (see CPU.greater_equal)
      def greater_equal(a, b)
        float(elementwise(:greater_equal, a, b))
      end

      # (see CPU.all_finite?)
      def all_finite?(x)
        return true if x.size.zero? || x.dtype == :i32

        # A maximum with a NaN is NaN.
        max(abs(x)).item.finite?
      end

      # --- Linear algebra -----------------------------------------------------

      # (see CPU.matmul)
      def matmul(a, b)
        Ops.matmul(a, b, false, false)
      end

      # (see CPU.solve)
      def solve(a, b)
        Ops.solve(a, b)
      end

      # (see CPU.inv)
      def inv(a)
        Ops.inv(a)
      end

      # (see CPU.logdet)
      def logdet(a)
        Ops.logdet(a)
      end

      # --- Losses support -----------------------------------------------------

      # (see CPU.one_hot)
      def one_hot(indices, num_classes)
        indices = native?(indices) ? Ops.cast(indices, :i32) : from(::Maurograd::CPU.array(indices, :i32))
        Kernels.one_hot(indices, num_classes, :f32)
      end

      # --- Helpers ------------------------------------------------------------

      # x in f32 if it is i32, else x (see CPU.float).
      #
      # @param x [Maurograd::CUDA::Array]
      # @return [Maurograd::CUDA::Array]
      def float(x)
        (x.dtype == :i32) ? Ops.cast(x, :f32) : x
      end

      # @private
      def axes(x, axis) = axis.nil? ? (0...x.ndim).to_a : Array(axis)
      private_class_method :axes

      # @private
      def elementwise(op, a, b)
        return Ops.scalar(op, a, b) if b.is_a?(Numeric)

        a.is_a?(Numeric) ? Ops.scalar(op, b, a, first: true) : Ops.binary(op, a, b)
      end
      private_class_method :elementwise
    end

    module CUDA
      # The CUDA backend's IR kernels (see CPU::Kernels for the contract).
      #
      # Each result is an array object of its own, never an operand itself,
      # though it may share its memory: compiled plans (IR::Executor)
      # release the arrays they are done with, one by one.
      module Kernels
        # The extension's functions.
        Lib = Maurograd::CUDA

        # The generated kernels.
        Ops = Maurograd::CUDA::Ops

        # The kernels of batch and group normalization.
        Normalization = Maurograd::CUDA::Normalization

        module_function

        # --- Memory -------------------------------------------------------------

        # Frees arrays a plan made and is done with.
        #
        # @param arrays [Array<Maurograd::CUDA::Array>]
        # @return [nil]
        def release(*arrays) = Lib.release(*arrays)

        # Frees what a `_saving` kernel kept, once its last `_using` kernel
        # has run: the indices of a max pooling, the statistics of a
        # normalization (the rest is the plan's).
        #
        # @param saved [Hash{Symbol => Object}]
        # @return [nil]
        def release_saved(saved) = Lib.release(*[saved[:argmax], *saved[:statistics]].compact)

        # @private
        def own(y, x) = y.equal?(x) ? Lib.broadcast_to(x, x.shape) : y
        private_class_method :own

        # --- Unary --------------------------------------------------------------

        # (see CPU::Kernels.neg)
        def neg(x) = Ops.unary(:neg, x)

        # (see CPU::Kernels.abs)
        def abs(x) = Ops.unary(:abs, x)

        # (see CPU::Kernels.exp)
        def exp(x) = Ops.unary(:exp, x)

        # (see CPU::Kernels.log)
        def log(x) = Ops.unary(:log, x)

        # (see CPU::Kernels.log1p)
        def log1p(x) = Ops.unary(:log1p, x)

        # (see CPU::Kernels.sin)
        def sin(x) = Ops.unary(:sin, x)

        # (see CPU::Kernels.cos)
        def cos(x) = Ops.unary(:cos, x)

        # (see CPU::Kernels.sqrt)
        def sqrt(x) = Ops.unary(:sqrt, x)

        # (see CPU::Kernels.tanh)
        def tanh(x) = Ops.unary(:tanh, x)

        # (see CPU::Kernels.logistic)
        def logistic(x) = Ops.unary(:logistic, x)

        # (see CPU::Kernels.relu)
        def relu(x) = Ops.unary(:relu, x)

        # (see CPU::Kernels.pow)
        def pow(x, exponent) = Ops.pow(x, exponent)

        # --- Binary (broadcasting) ----------------------------------------------

        # (see CPU::Kernels.add)
        def add(a, b) = Ops.binary(:add, a, b)

        # (see CPU::Kernels.sub)
        def sub(a, b) = Ops.binary(:sub, a, b)

        # (see CPU::Kernels.mul)
        def mul(a, b) = Ops.binary(:mul, a, b)

        # (see CPU::Kernels.div)
        def div(a, b) = Ops.binary(:div, a, b)

        # (see CPU::Kernels.maximum)
        def maximum(a, b) = Ops.binary(:maximum, a, b)

        # (see CPU::Kernels.minimum)
        def minimum(a, b) = Ops.binary(:minimum, a, b)

        # (see CPU::Kernels.greater)
        def greater(a, b) = Ops.binary(:greater, a, b)

        # (see CPU::Kernels.greater_equal)
        def greater_equal(a, b) = Ops.binary(:greater_equal, a, b)

        # (see CPU::Kernels.relu_grad)
        def relu_grad(g, x) = Ops.binary(:relu_grad, g, x)

        # (see CPU::Kernels.tanh_grad)
        def tanh_grad(g, y) = Ops.binary(:tanh_grad, g, y)

        # (see CPU::Kernels.logistic_grad)
        def logistic_grad(g, y) = Ops.binary(:logistic_grad, g, y)

        # --- Reductions ---------------------------------------------------------

        # (see CPU::Kernels.reduce_sum)
        def reduce_sum(x, axes, keepdims) = own(Ops.reduce(:reduce_sum, x, axes, keepdims), x)

        # (see CPU::Kernels.reduce_max)
        def reduce_max(x, axes, keepdims) = own(Ops.reduce(:reduce_max, x, axes, keepdims), x)

        # --- Shape (views where the data allows) ----------------------------------

        # (see CPU::Kernels.reshape)
        def reshape(x, shape) = Lib.reshape(Ops.contiguous(x), shape)

        # (see CPU::Kernels.transpose)
        def transpose(x, perm) = Lib.transpose(x, perm)

        # (see CPU::Kernels.broadcast_to)
        def broadcast_to(x, shape) = Lib.broadcast_to(x, shape)

        # (see CPU::Kernels.slice)
        def slice(x, axis, start, stop) = Lib.slice(x, axis, start, stop)

        # (see CPU::Kernels.pad)
        def pad(x, axis, before, after) = CUDA.pad(x, axis, before, after)

        # (see CPU::Kernels.concat)
        def concat(xs, axis) = CUDA.concat(xs, axis)

        # --- Linear algebra -----------------------------------------------------

        # (see CPU::Kernels.matmul)
        def matmul(a, b, transpose_a, transpose_b) = Ops.matmul(a, b, transpose_a, transpose_b)

        # (see CPU::Kernels.solve)
        def solve(a, b) = Ops.solve(a, b)

        # (see CPU::Kernels.inv)
        def inv(a) = Ops.inv(a)

        # (see CPU::Kernels.logdet)
        def logdet(a) = Ops.logdet(a)

        # --- Convolution and pooling ----------------------------------------------

        # (see CPU::Kernels.conv2d)
        # Needs cuDNN (as the next two): NotImplementedError without.
        def conv2d(x, w, stride, padding) = Ops.conv2d(x, w, stride, padding)

        # (see CPU::Kernels.conv_transpose2d)
        def conv_transpose2d(x, w, stride, padding, output_padding) = Ops.conv_transpose2d(x, w, stride, padding, output_padding)

        # (see CPU::Kernels.conv2d_weight_grad)
        def conv2d_weight_grad(x, g, kernel, stride, padding) = Ops.conv2d_weight_grad(x, g, kernel, stride, padding)

        # (see CPU::Kernels.maxpool2d)
        def maxpool2d(x, kernel, stride, padding) = Ops.maxpool2d(x, kernel, stride, padding).first

        # (see CPU::Kernels.maxpool2d_saving)
        def maxpool2d_saving(x, kernel, stride, padding)
          y, argmax = Ops.maxpool2d(x, kernel, stride, padding)
          [y, {x: x, kernel: kernel, stride: stride, padding: padding, argmax: argmax}]
        end

        # (see CPU::Kernels.maxpool2d_grad)
        def maxpool2d_grad(g, x, kernel, stride, padding)
          Ops.maxpool2d_grad(g, Ops.maxpool2d(x, kernel, stride, padding).last, x, kernel, stride, padding)
        end

        # (see CPU::Kernels.maxpool2d_grad_using)
        def maxpool2d_grad_using(saved, g, x, kernel, stride, padding)
          return nil unless saved[:x].equal?(x) && saved[:kernel] == kernel && saved[:stride] == stride && saved[:padding] == padding

          Ops.maxpool2d_grad(g, saved[:argmax], x, kernel, stride, padding)
        end

        # --- Normalization ------------------------------------------------------

        # (see CPU::Kernels.batchnorm2d)
        def batchnorm2d(x, gamma, beta, eps)
          y, statistics = Normalization.batchnorm2d(x, gamma, beta, eps)
          Lib.release(*statistics)
          y
        end

        # batchnorm2d, keeping the channels' statistics for
        # .batchnorm2d_grad_using.
        #
        # @return [Array(Maurograd::CUDA::Array, Hash)] [y, side data]
        def batchnorm2d_saving(x, gamma, beta, eps)
          y, statistics = Normalization.batchnorm2d(x, gamma, beta, eps)
          [y, {x: x, eps: eps, statistics: statistics}]
        end

        # (see CPU::Kernels.batchnorm2d_grad)
        def batchnorm2d_grad(g, x, gamma, eps) = Normalization.batchnorm2d_grad(g, x, gamma, nil, eps)

        # batchnorm2d_grad with what batchnorm2d_saving kept, for the same x
        # and eps; else nil.
        #
        # @return [Array<Maurograd::CUDA::Array>, nil]
        def batchnorm2d_grad_using(saved, g, x, gamma, eps)
          return nil unless saved[:x].equal?(x) && saved[:eps] == eps

          Normalization.batchnorm2d_grad(g, x, gamma, saved[:statistics], eps)
        end

        # (see CPU::Kernels.batchnorm2d_statistics)
        def batchnorm2d_statistics(x)
          mean, inv_std, variance = Normalization.statistics(x, nil, 0)
          Lib.release(inv_std)
          [mean, variance]
        end

        # (see CPU::Kernels.batchnorm2d_statistics_using)
        def batchnorm2d_statistics_using(saved, x)
          return nil unless saved[:x].equal?(x)

          mean, _, variance = saved[:statistics]
          [mean, variance].map { |a| Lib.broadcast_to(a, a.shape) } # (the plan releases both)
        end

        # (see CPU::Kernels.group_norm)
        def group_norm(x, gamma, beta, groups, eps)
          y, statistics = Normalization.group_norm(x, gamma, beta, groups, eps)
          Lib.release(*statistics)
          y
        end

        # group_norm, keeping the groups' statistics for
        # .group_norm_grad_using.
        #
        # @return [Array(Maurograd::CUDA::Array, Hash)] [y, side data]
        def group_norm_saving(x, gamma, beta, groups, eps)
          y, statistics = Normalization.group_norm(x, gamma, beta, groups, eps)
          [y, {x: x, groups: groups, eps: eps, statistics: statistics}]
        end

        # (see CPU::Kernels.group_norm_grad)
        def group_norm_grad(g, x, gamma, groups, eps) = Normalization.group_norm_grad(g, x, gamma, groups, nil, eps)

        # group_norm_grad with what group_norm_saving kept, for the same x,
        # groups and eps; else nil.
        #
        # @return [Array<Maurograd::CUDA::Array>, nil]
        def group_norm_grad_using(saved, g, x, gamma, groups, eps)
          return nil unless saved[:x].equal?(x) && saved[:groups] == groups && saved[:eps] == eps

          Normalization.group_norm_grad(g, x, gamma, groups, saved[:statistics], eps)
        end

        # --- Creation -----------------------------------------------------------

        # (see CPU::Kernels.constant)
        def constant(value, dtype) = Lib.full([], value, dtype)

        # (see CPU::Kernels.one_hot)
        # Reads the indices' range back, to check it: a kernel can't raise.
        # Compiled code runs one_hot_unchecked instead, unless it checks.
        def one_hot(indices, num_classes, dtype)
          if indices.size.positive?
            low = -Ops.reduce(:reduce_max, -indices, (0...indices.ndim).to_a, false).item
            high = Ops.reduce(:reduce_max, indices, (0...indices.ndim).to_a, false).item
            out = [low, high].find { |i| !i.between?(0, num_classes - 1) }
            raise ArgumentError, "one_hot: index #{out} out of range for #{num_classes} classes" if out
          end
          one_hot_unchecked(indices, num_classes, dtype)
        end

        # one_hot without waiting for the GPU to check the indices: one out
        # of range gives a row of zeros.
        def one_hot_unchecked(indices, num_classes, dtype) = Ops.one_hot(indices, num_classes, dtype)

        # (see CPU::Kernels.cast)
        def cast(x, dtype) = own(Ops.cast(x, dtype), x)

        # --- Random (the CPU backend's generator, copied to the GPU) --------------

        # (see CPU::Kernels.random_normal)
        def random_normal(shape, dtype) = CUDA.from(CUDA.generator.normal(shape, dtype))

        # (see CPU::Kernels.random_uniform)
        def random_uniform(shape, dtype) = CUDA.from(CUDA.generator.uniform(shape, dtype))

        # (see CPU::Kernels.random_bernoulli)
        def random_bernoulli(shape, p, dtype) = CUDA.from(CUDA.generator.bernoulli(shape, p, dtype))
      end

      module_function

      # (see CPU.ir_kernels)
      def ir_kernels = Kernels

      # (see CPU.ir_dtype)
      def ir_dtype(x) = x.dtype

      # Compiles an IR function for the GPU (Trace runs its functions with
      # it): a CUDA::FusedExecutor, running chains of elementwise ops as
      # generated kernels, or, with MAUROGRAD_FUSE=0, an IR::Executor.
      #
      # @param function [IR::Function]
      # @param check [Boolean] (see IR::Executor#initialize)
      # @return [Maurograd::CUDA::FusedExecutor, IR::Executor]
      def compile(function, check: Eager.check?)
        (CPU.fuse? ? Lib::FusedExecutor : IR::Executor).new(function, backend: self, check: check)
      end
    end

    register(:cuda, CUDA)
  end
end
