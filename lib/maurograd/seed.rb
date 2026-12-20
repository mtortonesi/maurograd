module Maurograd
  # Seeds every source of randomness Maurograd's layers rely on by default,
  # so a full run becomes reproducible from one call - instead of having to
  # pass seed: to every single layer by hand. Unseeded, the generators start
  # from random seeds.
  #
  # Affects:
  # - Weight initialization in any layer constructed without its own
  #   explicit seed: (Layers::Conv2D, Layers::Linear), which draws from
  #   the CPU backend's generator (Maurograd::CPU.generator).
  # - Random tensors and dropout masks (Maurograd.randn, Layers::Dropout,
  #   IR::Compositions.dropout), drawn from each loaded backend's
  #   generator (the CPU backend's on the CPU and Ruby backends, MLX's own
  #   on the MLX backend).
  # - Ruby's own Kernel#rand, in case other code relies on it.
  #
  # Does NOT affect Datasets::Batching.batches, which already has its own
  # independent seed: (default 0, so it's already deterministic on its own)
  # - pass seed: there directly if you also want to control data order.
  #
  # @param n [Integer]
  # @return [Integer] n
  def self.seed!(n)
    if defined?(Trace) && Trace.current
      raise TraceError, "Maurograd.seed! inside a trace: seed before running the traced code"
    end

    srand(n)
    @initial_seed = n
    # Every loaded backend's own generator (the CPU backend is always
    # loaded). Backends loaded later start from n (see initial_seed).
    Backends.loaded.each { |b| b.seed(n) } if defined?(Backends)
    n
  end

  # The seed Maurograd.seed! was last given, if any: a backend loaded after
  # it (MLX) starts its generator from it, so that seeding before the
  # backend is first used still makes its draws reproducible.
  #
  # @return [Integer, nil]
  def self.initial_seed = @initial_seed
end
