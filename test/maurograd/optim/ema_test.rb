require "maurograd"

describe Maurograd::Optim::EMA do
  def param(*values) = Maurograd::Tensor.new(Numo::SFloat[*values], requires_grad: true)

  it "averages parameters exponentially, starting from their initial values" do
    w = param(0.0, 10.0)
    ema = subject.new([w], decay: 0.9)
    w.data = Numo::SFloat[1.0, 0.0]
    ema.update
    expect((numo(ema.averages.first) - Numo::SFloat[0.1, 9.0]).abs.max).to be < 1e-6
    w.data = Numo::SFloat[2.0, 0.0]
    ema.update
    expect((numo(ema.averages.first) - Numo::SFloat[0.29, 8.1]).abs.max).to be < 1e-6
    expect(ema.updates).to be == 2
  end

  it "converges to a constant parameter, and with warmup does so from the first steps" do
    w = param(0.0)
    plain = subject.new([w], decay: 0.999)
    warm = subject.new([w], decay: 0.999, warmup: true)
    expect(warm.current_decay).to be == 0.1
    w.data = Numo::SFloat[1.0]
    100.times do
      plain.update
      warm.update
    end
    expect(plain.averages.first[0]).to be < 0.1
    expect(warm.averages.first[0]).to be > 0.99
    expect(warm.current_decay).to be < 0.999
  end

  it "swaps the averages in for a block, restoring the trained values even if it raises" do
    w = param(0.0)
    ema = subject.new([w], decay: 0.5)
    w.data = Numo::SFloat[4.0]
    ema.update
    seen = nil
    ema.swap { seen = numo(w.data)[0] }
    expect(seen).to be == 2.0
    expect(numo(w.data)[0]).to be == 4.0
    expect { ema.swap { raise "boom" } }.to raise_exception(RuntimeError)
    expect(numo(w.data)[0]).to be == 4.0
    ema.copy_to_params
    expect(numo(w.data)[0]).to be == 2.0
  end

  it "rejects decays outside [0, 1)" do
    expect { subject.new([param(0.0)], decay: 1.0) }.to raise_exception(ArgumentError)
  end
end
