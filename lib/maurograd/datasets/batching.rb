module Maurograd
  module Datasets
    # Minibatches of an image dataset.
    module Batching
      # The dataset in minibatches, as an Enumerator of [x_batch, y_batch].
      # The shuffle has its own random generator, seeded with seed, so the
      # order is reproducible and independent of Maurograd.seed!.
      #
      #   Batching.batches(x, y, batch_size: 128).each { |xb, yb| ... }
      #
      # @param x [Maurograd::CPU::Array, host data] images, [N, C, H, W]
      # @param y [Maurograd::CPU::Array, host data] labels, [N]
      # @param batch_size [Integer]
      # @param shuffle [Boolean]
      # @param seed [Integer] the shuffle's seed
      # @param drop_last [Boolean] skip a last batch smaller than batch_size
      # @return [Enumerator<Array(Maurograd::CPU::Array, Maurograd::CPU::Array)>]
      def self.batches(x, y, batch_size: 64, shuffle: true, seed: 0, drop_last: false)
        x = CPU.host(x)
        y = CPU.host(y)
        n = x.shape[0]
        idx = (0...n).to_a

        if shuffle
          rng = Random.new(seed)
          idx = idx.shuffle(random: rng)
        end

        Enumerator.new do |enum|
          idx.each_slice(batch_size) do |ii|
            next if drop_last && ii.length < batch_size

            enum << [CPU.take(x, ii), CPU.take(y, ii)]
          end
        end
      end
    end
  end
end
