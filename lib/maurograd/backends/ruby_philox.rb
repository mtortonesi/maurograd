module Maurograd
  module Backends
    module Ruby
      # Philox4x32-10 in Ruby: the CPU backend's random number rules (see
      # Maurograd::CPU.random), so that a seed gives the same values on both
      # backends.
      module Philox
        # Philox4x32's first multiplier (Salmon et al. 2011).
        M0 = 0xD2511F53

        # Philox4x32's second multiplier.
        M1 = 0xCD9E8D57

        # The increment of the key's first word at each round.
        W0 = 0x9E3779B9

        # The increment of the key's second word at each round.
        W1 = 0xBB67AE85

        # 32 bits.
        MASK32 = 0xFFFFFFFF

        # 64 bits: counters wrap around at 2**64.
        MASK64 = (2**64) - 1

        # 2^-24, the scale of float32 uniforms.
        U24 = 1.0 / 16_777_216.0

        # 2^-53, the scale of float64 uniforms.
        U53 = 1.0 / 9_007_199_254_740_992.0

        module_function

        # The four 32-bit words of a block: Philox4x32-10 of the counter
        # words under the key words.
        #
        # @param counter [::Array<Integer>] 4 words
        # @param key [::Array<Integer>] 2 words
        # @return [::Array<Integer>] 4 words
        def philox4x32(counter, key)
          c0, c1, c2, c3 = counter
          k0, k1 = key
          10.times do |r|
            if r > 0
              k0 = (k0 + W0) & MASK32
              k1 = (k1 + W1) & MASK32
            end
            p0 = M0 * c0
            p1 = M1 * c2
            c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & MASK32, (p0 >> 32) ^ c3 ^ k1, p0 & MASK32
          end
          [c0, c1, c2, c3]
        end

        # Values drawn from blocks counter, counter + 1, ... under key, by
        # the rules of Maurograd::CPU.random.
        #
        # @param kind [Symbol] :uniform, :normal or :bernoulli
        # @param shape [::Array<Integer>]
        # @param dtype [Symbol] :f32 or :f64
        # @param key [Integer] in 0...2**64
        # @param counter [Integer] in 0...2**64
        # @param p [Numeric, nil] the probability of a 1, for :bernoulli
        # @return [::Array(Ruby::Array, Integer)] [values, next counter]
        # @raise [ArgumentError] for an unknown kind, a dtype that isn't
        #   a float, or p outside [0, 1]
        def random(kind, shape, dtype, key, counter, p = nil)
          raise ArgumentError, "unknown distribution #{kind.inspect}" unless %i[uniform normal bernoulli].include?(kind)
          raise ArgumentError, "random: needs f32 or f64" unless %i[f32 f64].include?(dtype)
          if kind == :bernoulli
            raise ArgumentError, "p must be in [0, 1], got #{p}" unless p.is_a?(Numeric) && p.between?(0, 1)
          elsif !p.nil?
            raise ArgumentError, "p is only for :bernoulli"
          end

          n = shape.reduce(1, :*)
          keys = [key & MASK32, key >> 32]
          values = []
          per_block = (kind == :normal || (kind == :uniform && dtype == :f64)) ? 2 : 4
          blocks = (n + per_block - 1) / per_block
          blocks.times do
            w = philox4x32([counter & MASK32, counter >> 32, 0, 0], keys)
            counter = (counter + 1) & MASK64
            case kind
            when :normal
              r = Math.sqrt(-2.0 * Math.log(1.0 - u53(w[0], w[1])))
              t = 2.0 * Math::PI * u53(w[2], w[3])
              values << (r * Math.cos(t)) << (r * Math.sin(t))
            when :uniform
              if dtype == :f64
                values << u53(w[0], w[1]) << u53(w[2], w[3])
              else
                w.each { |word| values << ((word >> 8) * U24) }
              end
            else
              w.each { |word| values << ((((word >> 8) * U24) < p) ? 1.0 : 0.0) }
            end
          end
          values.pop(values.size - n)
          [Array.new(Ruby.input(values, dtype), shape, dtype), counter]
        end

        # A float64 uniform from two words: 53 bits.
        #
        # @private
        def u53(a, b) = (((a >> 5) * 67_108_864.0) + (b >> 6)) * U53
      end
    end
  end
end
