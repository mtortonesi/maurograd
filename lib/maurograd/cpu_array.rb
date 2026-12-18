# frozen_string_literal: true

# Loads the maurograd_cpu extension: the CPU backend's own arrays
# (Maurograd::CPU::Array) and kernels (functions of Maurograd::CPU), with
# no Numo. In a repo checkout the compiled artifact lives under ext/; an
# installed gem has it on the load path.
begin
  require "maurograd_cpu"
rescue LoadError
  candidates = Dir.glob(File.join(File.expand_path("../..", __dir__), "ext", "maurograd_cpu", "maurograd_cpu.{bundle,so}"))
  raise LoadError, "cannot load the native extension maurograd_cpu: build it with ./bin/build_ext" if candidates.empty?

  require candidates.first
end

module Maurograd
  # The CPU backend's arrays and kernels (the maurograd_cpu C extension).
  #
  # The kernels are module functions taking and returning arrays:
  # CPU.add(a, b), CPU.reduce_sum(x, [1], false), CPU.matmul(a, b, false,
  # true). Binary kernels broadcast as NumPy does; a Ruby number takes the
  # other operand's dtype; arrays of different dtypes raise ArgumentError.
  # Results are new contiguous arrays, except for the views reshape (of
  # contiguous data), transpose, broadcast_to and slice return.
  module CPU
    # Numo classes for each dtype (Numo is optional: see #to_numo).
    NUMO_CLASS_NAMES = {f32: "SFloat", f64: "DFloat", i32: "Int32"}.freeze

    # An N-dimensional array of :f32, :f64 or :i32 values: a view (shape,
    # strides, offset) of storage it may share with other views. Arrays
    # are never changed in place.
    #
    # Arithmetic (+ - * / ** and unary minus) broadcasts, and takes Ruby
    # numbers on either side; `==` compares whole arrays (dtype, shape,
    # values). Element access is read-only: a[i, j].
    class Array
      # A short description: dtype, shape and the values (elided when
      # there are many).
      #
      # @return [String] e.g. "#<Maurograd::CPU::Array f32[2,3] [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]>"
      def inspect
        values = (size <= 64) ? to_a.inspect : "[#{size} values]"
        "#<#{self.class.name} #{dtype}[#{shape.join(",")}] #{values}>"
      end

      alias_method :to_s, :inspect

      # The array itself: arrays are never changed, so a copy would be
      # indistinguishable from it (as for Integer#dup).
      #
      # @return [Maurograd::CPU::Array] self
      def dup = self

      # The array itself (see #dup).
      #
      # @param freeze [Boolean, nil] ignored
      # @return [Maurograd::CPU::Array] self
      def clone(freeze: nil) = self

      # A Numo copy of the values. Needs Numo, which Maurograd doesn't
      # depend on: `require "numo/narray"` first.
      #
      # @return [Numo::NArray] Numo::SFloat, DFloat or Int32
      # @raise [LoadError] if Numo isn't loaded
      def to_numo
        CPU.numo_class(dtype).from_binary(to_binary, shape)
      end
    end

    # A counter-based random number generator (Philox4x32-10, see
    # CPU.random): a 64-bit key, set by the seed, and a counter that each
    # draw advances. The same seed gives the same values on every machine
    # and on the Ruby backend.
    class Generator
      # Keys and counters are 64-bit.
      MASK = (2**64) - 1

      # @return [Integer] the key, from the seed
      attr_reader :key

      # @return [Integer] the first block the next draw uses
      attr_reader :counter

      # @param seed [Integer, nil] nil for a random seed
      def initialize(seed = nil)
        seed(seed)
      end

      # Restarts the generator from a seed.
      #
      # @param n [Integer, nil] any Integer (taken modulo 2**64); nil for a
      #   random seed
      # @return [self]
      def seed(n = nil)
        @key = (n.nil? ? Random.new_seed : n) & MASK
        @counter = 0
        self
      end

      # Samples of the uniform distribution on [0, 1).
      #
      # @param shape [Array<Integer>]
      # @param dtype [Symbol] :f32 or :f64
      # @return [Array]
      def uniform(shape, dtype = :f32) = draw(:uniform, shape, dtype)

      # Samples of the standard normal distribution N(0, 1).
      #
      # @param shape [Array<Integer>]
      # @param dtype [Symbol] :f32 or :f64
      # @return [Array]
      def normal(shape, dtype = :f32) = draw(:normal, shape, dtype)

      # 1 with probability p, 0 otherwise.
      #
      # @param shape [Array<Integer>]
      # @param p [Numeric] in [0, 1]
      # @param dtype [Symbol] :f32 or :f64
      # @return [Array]
      def bernoulli(shape, p, dtype = :f32) = draw(:bernoulli, shape, dtype, p)

      # Draws values from the next blocks of the stream, and advances the
      # counter past them. The sampler turns blocks into values: CPU.random
      # gives CPU arrays; the Ruby backend's sampler computes the same
      # values in Ruby (Backends::Ruby::Philox.random).
      #
      # @param kind [Symbol] :uniform, :normal or :bernoulli
      # @param shape [Array<Integer>]
      # @param dtype [Symbol] :f32 or :f64
      # @param p [Numeric, nil] the probability of a 1, for :bernoulli
      # @param sampler [#random] random(kind, shape, dtype, key, counter, p)
      #   giving [values, next counter]
      # @return [Object] the sampler's values
      def draw(kind, shape, dtype, p = nil, sampler: CPU)
        values, counter = sampler.random(kind, shape, dtype, @key, @counter, p)
        @counter = counter & MASK
        values
      end
    end

    # The CPU backend's generator (Maurograd.seed! seeds it), random
    # unless seeded.
    #
    # @return [Generator]
    def self.generator
      @generator ||= Generator.new
    end

    # Host data as a CPU array: a CPU array is returned as it is; Ruby
    # numbers and (nested) Arrays become :f32; Numo arrays (see
    # .from_numo) and other backends' arrays (anything with #to_host) are
    # copied.
    #
    # @param x [Array, Numeric, ::Array, Numo::NArray, #to_host]
    # @return [Array]
    # @raise [TypeError] for anything else
    def self.host(x)
      case x
      when Array then x
      when Numeric, ::Array then array(x, :f32)
      else
        return from_numo(x) if defined?(::Numo::NArray) && x.is_a?(::Numo::NArray)
        return x.to_host if x.respond_to?(:to_host)

        raise TypeError, "can't make a CPU array of #{x.class}"
      end
    end

    # The Numo class for a dtype.
    #
    # @param dtype [Symbol] :f32, :f64 or :i32
    # @return [Class] Numo::SFloat, Numo::DFloat or Numo::Int32
    # @raise [LoadError] if Numo isn't loaded
    def self.numo_class(dtype)
      raise LoadError, "Numo isn't loaded: Maurograd doesn't need it, but converting to and from Numo does (gem install numo-narray-alt, then require \"numo/narray\")" unless defined?(::Numo::NArray)

      ::Numo.const_get(NUMO_CLASS_NAMES.fetch(dtype))
    end

    # A CPU array with a Numo array's values: SFloat becomes :f32, DFloat
    # :f64, and integer and boolean (Bit) arrays :i32.
    #
    # @param x [Numo::NArray]
    # @return [Array]
    # @raise [ArgumentError] for complex arrays
    def self.from_numo(x)
      dtype = case x
      when ::Numo::SFloat then :f32
      when ::Numo::DFloat then :f64
      when ::Numo::Int32 then :i32
      when ::Numo::Int8, ::Numo::Int16, ::Numo::Int64, ::Numo::UInt8, ::Numo::UInt16, ::Numo::UInt32, ::Numo::UInt64, ::Numo::Bit
        x = ::Numo::Int32.cast(x)
        :i32
      else
        raise ArgumentError, "no CPU dtype for #{x.class}"
      end
      x = x.dup unless x.contiguous?
      from_binary(x.to_binary, dtype, x.shape)
    end
  end
end
