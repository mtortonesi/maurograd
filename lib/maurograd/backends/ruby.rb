require_relative "../backends"
require_relative "../cpu_array"

module Maurograd
  module Backends
    # Ruby backend: arrays and kernels in plain Ruby, with no native code
    # of its own. It is the semantic reference for the other backends
    # (every kernel a few readable loops) and runs wherever Ruby does; on
    # CRuby it is 100 to 1000 times slower than the CPU backend, so it is
    # meant for checking, not for training.
    #
    # Native arrays are Backends::Ruby::Array: a flat, frozen Ruby Array
    # of Floats (Integers for :i32) with a shape and a dtype. Same
    # interface and semantics as Backends::CPU (the reference
    # implementation of the interface, see there for what each method
    # does), except that:
    #
    # - float32 arrays compute in Ruby's double precision: values enter
    #   rounded to float32 (from host data, casts, random draws), results
    #   stay in double, and leave rounded to float32 (#to_host, #item). They
    #   differ from the CPU backend's in the last float32 bits.
    #
    # - views copy: transpose, slice and broadcast_to give new arrays.
    #
    # - ops without a kernel here run as their decompositions: batch and
    #   group normalization, logsumexp and log_softmax (see IR::Interpreter).
    #
    # Random numbers come from the CPU backend's generator
    # (Maurograd::CPU.generator), drawn by the same Philox rules computed in
    # Ruby (Philox): the same seed gives the same values on both backends.
    module Ruby
      # An N-dimensional array of :f32, :f64 or :i32 values, stored
      # row-major in a flat Ruby Array. Arrays are never changed in place.
      #
      # Arithmetic (+ - * / ** and unary minus) broadcasts, and takes Ruby
      # numbers on either side; `==` compares whole arrays (dtype, shape,
      # values). Element access is read-only: a[i, j].
      class Array
        # @return [::Array<Float, Integer>] the values, row-major (frozen)
        attr_reader :values

        # @return [::Array<Integer>] the dimensions (frozen)
        attr_reader :shape

        # @return [Symbol] :f32, :f64 or :i32
        attr_reader :dtype

        # Wraps values without checking or copying them: the caller hands
        # them over (they are frozen).
        #
        # @param values [::Array<Float, Integer>] row-major, shape's size
        # @param shape [::Array<Integer>]
        # @param dtype [Symbol] :f32, :f64 or :i32
        def initialize(values, shape, dtype)
          @values = values.freeze
          @shape = shape.frozen? ? shape : shape.dup.freeze
          @dtype = dtype
        end

        # @return [Integer] the number of elements
        def size = @values.size

        # @return [Integer] the number of dimensions
        def ndim = @shape.size

        # Always true: the values are row-major, with no gaps.
        #
        # @return [Boolean]
        def contiguous? = true

        # @param other [Array, Numeric]
        # @return [Array] self + other, broadcasting
        def +(other) = Kernels.add(self, operand(other))

        # @param other [Array, Numeric]
        # @return [Array] self - other, broadcasting
        def -(other) = Kernels.sub(self, operand(other))

        # @param other [Array, Numeric]
        # @return [Array] self * other, broadcasting
        def *(other) = Kernels.mul(self, operand(other))

        # @param other [Array, Numeric]
        # @return [Array] self / other, broadcasting
        def /(other) = Kernels.div(self, operand(other))

        # @param other [Numeric] the exponent
        # @return [Array] self ** other
        # @raise [TypeError] for an exponent that isn't a number
        def **(other)
          raise TypeError, "** takes a number, got #{other.class}" unless other.is_a?(Numeric)

          Kernels.pow(self, other)
        end

        # @return [Array] -self
        def -@ = Kernels.neg(self)

        # Lets a Ruby number come first: 2.0 - a.
        #
        # @param other [Numeric]
        # @return [::Array(Array, Array)] [other as a scalar of this dtype, self]
        def coerce(other) = [Ruby.scalar(other, @dtype), self]

        # The values as nested Ruby Arrays (a number for a 0-dimensional
        # array), float32 values rounded to float32.
        #
        # @return [::Array, Numeric]
        def to_a
          flat = Ruby.output(@values, @dtype)
          return flat.first if @shape.empty?

          Ruby.nest(flat, @shape)
        end

        # The single value of a one-element array.
        #
        # @return [Numeric]
        # @raise [ArgumentError] if the array has more than one element
        def item
          raise ArgumentError, "item needs a one-element array, got shape #{@shape.inspect}" unless size == 1

          Ruby.output(@values, @dtype).first
        end

        # One element: a[i, j] (negative indices count from the end).
        #
        # @param index [::Array<Integer>] one per dimension
        # @return [Numeric]
        # @raise [IndexError] for a wrong number of indices or one out of range
        def [](*index)
          raise IndexError, "needs #{ndim} indices, got #{index.size}" unless index.size == ndim

          flat = 0
          index.each_with_index do |i, axis|
            d = @shape[axis]
            i += d if i.negative?
            raise IndexError, "index #{index[axis]} out of range for axis #{axis} of size #{d}" unless i.between?(0, d - 1)

            flat = (flat * d) + i
          end
          Ruby.output([@values[flat]], @dtype).first
        end

        # Whole-array equality: same dtype, shape and values.
        #
        # @param other [Object]
        # @return [Boolean]
        def ==(other)
          other.is_a?(Array) && other.dtype == @dtype && other.shape == @shape && other.values == @values
        end

        alias_method :eql?, :==

        # @return [Integer]
        def hash = [@dtype, @shape, @values].hash

        # The array itself: arrays are never changed.
        #
        # @return [Array] self
        def dup = self

        # The array itself (see #dup).
        #
        # @param freeze [Boolean, nil] ignored
        # @return [Array] self
        def clone(freeze: nil) = self

        # The values as a CPU array (float32 rounded).
        #
        # @return [Maurograd::CPU::Array]
        def to_host = Ruby.to_host(self)

        # A Numo copy of the values (needs Numo loaded).
        #
        # @return [Numo::NArray]
        # @raise [LoadError] if Numo isn't loaded
        def to_numo = to_host.to_numo

        # A short description: dtype, shape and the values (elided when
        # there are many).
        #
        # @return [String]
        def inspect
          values = (size <= 64) ? to_a.inspect : "[#{size} values]"
          "#<#{self.class.name} #{@dtype}[#{@shape.join(",")}] #{values}>"
        end

        alias_method :to_s, :inspect

        private

        def operand(other) = other.is_a?(Numeric) ? Ruby.scalar(other, @dtype) : other
      end

      # Each dtype's pack directive, for conversions to and from host
      # memory (little-endian).
      PACK = {f32: "e*", f64: "E*", i32: "l<*"}.freeze

      module_function

      # The backend's name.
      #
      # @return [Symbol] :ruby
      def backend_name
        :ruby
      end

      # --- Conversion ---------------------------------------------------------

      # (see CPU.native?)
      def native?(x)
        x.is_a?(Array)
      end

      # Converts host data (see Backends::CPU.from) into a native array,
      # keeping its dtype.
      #
      # @param x [Numeric, ::Array, Maurograd::CPU::Array, Numo::NArray, native array of another backend]
      # @return [Array]
      def from(x)
        return x if native?(x)

        host = ::Maurograd::CPU.host(x)
        Array.new(host.to_binary.unpack(PACK.fetch(host.dtype)), host.shape, host.dtype)
      end

      # The values as a CPU array (float32 rounded).
      #
      # @param x [Array]
      # @return [Maurograd::CPU::Array]
      def to_host(x)
        ::Maurograd::CPU.from_binary(x.values.pack(PACK.fetch(x.dtype)), x.dtype, x.shape)
      end

      # (see CPU.to_numo)
      def to_numo(x)
        to_host(x).to_numo
      end

      # (see CPU.item)
      def item(x)
        x.item.to_f
      end

      # (see CPU.eval)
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
        Array.new(::Array.new(shape.reduce(1, :*), 0.0), shape, :f32)
      end

      # (see CPU.ones)
      def ones(shape)
        Array.new(::Array.new(shape.reduce(1, :*), 1.0), shape, :f32)
      end

      # (see CPU.bernoulli)
      def bernoulli(shape, keep_prob)
        Kernels.random_bernoulli(shape, keep_prob, :f32)
      end

      # Seeds the generator (#generator, the CPU backend's).
      #
      # @param n [Integer]
      # @return [void]
      def seed(n)
        generator.seed(n)
      end

      # (see CPU.normal)
      def normal(shape)
        Kernels.random_normal(shape, :f32)
      end

      # (see CPU.uniform)
      def uniform(shape)
        Kernels.random_uniform(shape, :f32)
      end

      # The generator the backend draws from: the CPU backend's, whose
      # streams Philox reproduces.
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
        Kernels.transpose(x, axes)
      end

      # (see CPU.slice)
      def slice(x, axis, start, stop)
        Kernels.slice(x, axis, start, stop)
      end

      # (see CPU.pad)
      def pad(x, axis, before, after)
        Kernels.pad(x, axis, before, after)
      end

      # (see CPU.concat)
      def concat(arrays, axis)
        Kernels.concat(arrays, axis)
      end

      # --- Reductions ---------------------------------------------------------

      # (see CPU.sum)
      def sum(x, axis: nil, keepdims: false)
        Kernels.reduce_sum(float(x), axes(x, axis), keepdims)
      end

      # (see CPU.mean)
      def mean(x, axis: nil, keepdims: false)
        list = axes(x, axis)
        count = list.reduce(1) { |n, a| n * x.shape[a] }
        sum(x, axis: list, keepdims: keepdims) / count
      end

      # (see CPU.max)
      def max(x, axis: nil, keepdims: false)
        Kernels.reduce_max(float(x), axes(x, axis), keepdims)
      end

      # --- Elementwise math ---------------------------------------------------

      # (see CPU.exp)
      def exp(x) = Kernels.exp(x)

      # (see CPU.log)
      def log(x) = Kernels.log(x)

      # (see CPU.sqrt)
      def sqrt(x) = Kernels.sqrt(x)

      # (see CPU.log1p)
      def log1p(x) = Kernels.log1p(x)

      # (see CPU.sin)
      def sin(x) = Kernels.sin(x)

      # (see CPU.cos)
      def cos(x) = Kernels.cos(x)

      # (see CPU.abs)
      def abs(x) = Kernels.abs(x)

      # (see CPU.maximum)
      def maximum(a, b) = Kernels.maximum(a, operand(b, a))

      # (see CPU.minimum)
      def minimum(a, b) = Kernels.minimum(a, operand(b, a))

      # (see CPU.greater)
      def greater(a, b) = float(Kernels.greater(a, operand(b, a)))

      # (see CPU.greater_equal)
      def greater_equal(a, b) = float(Kernels.greater_equal(a, operand(b, a)))

      # (see CPU.all_finite?)
      def all_finite?(x)
        x.dtype == :i32 || x.values.all?(&:finite?)
      end

      # --- Linear algebra -----------------------------------------------------

      # (see CPU.matmul)
      def matmul(a, b) = Kernels.matmul(a, b, false, false)

      # (see CPU.solve)
      def solve(a, b) = Kernels.solve(a, b)

      # (see CPU.inv)
      def inv(a) = Kernels.inv(a)

      # (see CPU.logdet)
      def logdet(a) = Kernels.logdet(a)

      # --- Encoding -----------------------------------------------------------

      # (see CPU.one_hot)
      def one_hot(indices, num_classes)
        indices = native?(indices) ? Kernels.cast(indices, :i32) : from(::Maurograd::CPU.array(indices, :i32))
        Kernels.one_hot(indices, num_classes, :f32)
      end

      # --- Helpers ------------------------------------------------------------

      # x as a float array: integer arrays become float32.
      #
      # @param x [Array]
      # @return [Array]
      # @private
      def float(x)
        (x.dtype == :i32) ? Kernels.cast(x, :f32) : x
      end

      # A 0-dimensional array of dtype holding a Ruby number.
      #
      # @param value [Numeric]
      # @param dtype [Symbol]
      # @return [Array]
      # @raise [ArgumentError] for a non-integral value of an :i32 array
      # @private
      def scalar(value, dtype)
        if dtype == :i32
          raise ArgumentError, "#{value} is not an i32 value" unless value == value.to_i && value.to_i.bit_length < 32

          Array.new([value.to_i], [], :i32)
        else
          Array.new(input([value.to_f], dtype), [], dtype)
        end
      end

      # Values entering a dtype: float32 ones rounded to float32.
      #
      # @param values [::Array<Float>]
      # @param dtype [Symbol]
      # @return [::Array<Float>]
      # @private
      def input(values, dtype)
        (dtype == :f32) ? values.pack("e*").unpack("e*") : values
      end

      # Values leaving the backend: float32 ones rounded to float32.
      #
      # @param values [::Array<Float, Integer>]
      # @param dtype [Symbol]
      # @return [::Array<Float, Integer>]
      # @private
      def output(values, dtype) = input(values, dtype)

      # Flat row-major values as nested Arrays of a shape (of rank >= 1).
      #
      # @param flat [::Array]
      # @param shape [::Array<Integer>]
      # @return [::Array]
      # @private
      def nest(flat, shape)
        return flat if shape.size == 1

        inner = shape[1..]
        chunk = inner.reduce(1, :*)
        ::Array.new(shape[0]) { |i| nest(flat[i * chunk, chunk], inner) }
      end

      # The reduction axes of the utilities' axis: argument.
      #
      # @private
      def axes(x, axis)
        axis.nil? ? (0...x.ndim).to_a : Kernel.Array(axis)
      end

      # The other operand of a utility: a number becomes a scalar of a's
      # dtype.
      #
      # @private
      def operand(b, a)
        b.is_a?(Numeric) ? scalar(b, a.dtype) : b
      end
    end

    register(:ruby, Ruby)
  end
end

require_relative "ruby_kernels"
require_relative "ruby_philox"
