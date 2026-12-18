require "maurograd"

describe Maurograd::Optim::LRScheduler do
  def optimizer(lr = 0.1)
    Maurograd::Optim::SGD.new([Maurograd::Tensor.new(Numo::SFloat[0.0], requires_grad: true)], lr: lr)
  end

  # The lrs an optimizer sees at steps 0...n.
  def lrs(schedule, n)
    Array.new(n) do
      lr = schedule.optimizer.lr
      schedule.step
      lr
    end
  end

  it "anneals with a cosine to eta_min, then stays there" do
    s = Maurograd::Optim::CosineAnnealingLR.new(optimizer, t_max: 4, eta_min: 0.01)
    got = lrs(s, 6)
    want = [0.1, 0.01 + 0.09 * (1 + Math.cos(Math::PI / 4)) / 2, 0.055, 0.01 + 0.09 * (1 + Math.cos(3 * Math::PI / 4)) / 2, 0.01, 0.01]
    got.zip(want).each { |g, w| expect((g - w).abs).to be < 1e-12 }
  end

  it "warms up linearly before the cosine" do
    s = Maurograd::Optim::CosineAnnealingLR.new(optimizer, t_max: 6, warmup: 2)
    got = lrs(s, 7)
    cosine = ->(progress) { 0.1 * (1 + Math.cos(Math::PI * progress)) / 2 } # over the 4 steps after warmup
    want = [0.05, 0.1, cosine.call(0), cosine.call(0.25), cosine.call(0.5), cosine.call(0.75), 0.0]
    got.zip(want).each { |g, w| expect((g - w).abs).to be < 1e-12 }
    expect { Maurograd::Optim::CosineAnnealingLR.new(optimizer, t_max: 2, warmup: 2) }.to raise_exception(ArgumentError)
  end

  it "decays in steps, or by any factor of the step" do
    got = lrs(Maurograd::Optim::StepLR.new(optimizer(1.0), step_size: 2, gamma: 0.5), 5)
    expect(got).to be == [1.0, 1.0, 0.5, 0.5, 0.25]
    got = lrs(Maurograd::Optim::LambdaLR.new(optimizer(1.0)) { |t| 1.0 / (t + 1) }, 3)
    expect(got).to be == [1.0, 0.5, 1.0 / 3]
  end

  it "sets the lr Adam uses" do
    w = Maurograd::Tensor.new(Numo::SFloat[0.0], requires_grad: true)
    adam = Maurograd::Optim::Adam.new([w], lr: 0.1)
    Maurograd::Optim::StepLR.new(adam, step_size: 1, gamma: 0.1).step
    w.grad = Numo::SFloat[1.0]
    adam.step
    expect((numo(w.data)[0] + 0.01).abs).to be < 1e-6 # Adam's first step moves by lr
  end
end
