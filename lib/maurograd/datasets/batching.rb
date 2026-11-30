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
      # @param x [Numo::NArray] images, [N, C, H, W]
      # @param y [Numo::NArray] labels, [N]
      # @param batch_size [Integer]
      # @param shuffle [Boolean]
      # @param seed [Integer] the shuffle's seed
      # @param drop_last [Boolean] skip a last batch smaller than batch_size
      # @return [Enumerator<Array(Numo::NArray, Numo::NArray)>]
      def self.batches(x, y, batch_size: 64, shuffle: true, seed: 0, drop_last: false)
        n = x.shape[0]
        idx = (0...n).to_a

        if shuffle
          rng = Random.new(seed)
          idx = idx.shuffle(random: rng)
        end

        Enumerator.new do |enum|
          idx.each_slice(batch_size) do |ii|
            next if drop_last && ii.length < batch_size

            xb = x[ii, true, true, true]
            yb = y[ii]
            enum << [xb, yb]
          end
        end
      end
    end
  end
end
