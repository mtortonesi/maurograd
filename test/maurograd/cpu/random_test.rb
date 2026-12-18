require "maurograd"

# Maurograd::CPU.random: Philox4x32-10 and the rules that turn its blocks
# into values, which the Ruby backend must follow too.
describe "Maurograd::CPU.random" do
  let(:c) { Maurograd::CPU }

  def words(counter, key) = Maurograd::CPU.philox4x32([counter & 0xffffffff, counter >> 32, 0, 0], [key & 0xffffffff, key >> 32])

  it "matches Random123's known-answer vectors" do
    expect(c.philox4x32([0, 0, 0, 0], [0, 0])).to be == [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    expect(c.philox4x32([0xffffffff] * 4, [0xffffffff] * 2)).to be == [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    expect(c.philox4x32([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]))
      .to be == [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
  end

  it "makes f32 uniforms from the top 24 bits of each word" do
    key, counter = 0x1234_5678_9abc_def0, (1 << 32) + 5
    values, next_counter = c.random(:uniform, [6], :f32, key, counter)
    expect(next_counter).to be == counter + 2
    want = (words(counter, key) + words(counter + 1, key)).first(6).map { |w| (w >> 8) / 16_777_216.0 }
    expect(values.to_a).to be == want
  end

  it "makes f64 uniforms from 53 bits of each pair of words" do
    values, next_counter = c.random(:uniform, [3], :f64, 7, 0)
    expect(next_counter).to be == 2
    w = words(0, 7) + words(1, 7)
    want = [[w[0], w[1]], [w[2], w[3]], [w[4], w[5]]].map { |a, b| (((a >> 5) * 67_108_864) + (b >> 6)) / 9_007_199_254_740_992.0 }
    expect(values.to_a).to be == want
  end

  it "makes normals by Box-Muller in double, rounded for f32" do
    values, next_counter = c.random(:normal, [3], :f64, 99, 10)
    expect(next_counter).to be == 12
    u = ->(a, b) { (((a >> 5) * 67_108_864) + (b >> 6)) / 9_007_199_254_740_992.0 }
    want = [10, 11].flat_map do |ctr|
      w = words(ctr, 99)
      r = Math.sqrt(-2.0 * Math.log(1.0 - u.call(w[0], w[1])))
      t = 2.0 * Math::PI * u.call(w[2], w[3])
      [r * Math.cos(t), r * Math.sin(t)]
    end
    expect(values.to_a).to be == want.first(3)
    expect(c.random(:normal, [3], :f32, 99, 10)[0]).to be == c.cast(values, :f32)
  end

  it "makes Bernoulli masks by comparing f32 uniforms with p" do
    uniform, = c.random(:uniform, [1000], :f32, 3, 0)
    mask, next_counter = c.random(:bernoulli, [1000], :f64, 3, 0, 0.3)
    expect(next_counter).to be == 250
    expect(mask.to_a).to be == uniform.to_a.map { |u| (u < 0.3) ? 1.0 : 0.0 }
    at = uniform.to_a[0]
    expect(c.random(:bernoulli, [1], :f32, 3, 0, at)[0].to_a).to be == [0.0]
    expect(c.random(:bernoulli, [1], :f32, 3, 0, at + 1e-9)[0].to_a).to be == [1.0]
    expect(c.random(:bernoulli, [100], :f32, 3, 0, 0)[0].to_a.uniq).to be == [0.0]
    expect(c.random(:bernoulli, [100], :f32, 3, 0, 1)[0].to_a.uniq).to be == [1.0]
  end

  it "is deterministic, and continues a stream from the counter it returns" do
    a, = c.random(:normal, [2, 3, 4], :f32, 5, 0)
    expect(c.random(:normal, [2, 3, 4], :f32, 5, 0)[0]).to be == a
    expect(c.random(:normal, [2, 3, 4], :f32, 6, 0)[0] == a).to be == false
    whole, = c.random(:uniform, [16], :f32, 5, 0)
    first, counter = c.random(:uniform, [8], :f32, 5, 0)
    second, = c.random(:uniform, [8], :f32, 5, counter)
    expect(first.to_a + second.to_a).to be == whole.to_a
    expect(c.random(:uniform, [], :f32, 5, 9)[1]).to be == 10
    expect(c.random(:uniform, [0], :f32, 5, 9)[1]).to be == 9
  end

  it "takes counters and keys up to 2**64 - 1, counters wrapping around" do
    values, next_counter = c.random(:uniform, [8], :f32, (2**64) - 1, (2**64) - 2)
    expect(values.shape).to be == [8]
    expect(next_counter).to be == 0
  end

  it "has the right moments" do
    n = 200_000
    u = c.random(:uniform, [n], :f64, 11, 0)[0].to_numo
    expect((u.mean - 0.5).abs).to be < 0.005
    expect((u.var - (1.0 / 12)).abs).to be < 0.002
    expect(u.min).to be >= 0.0
    expect(u.max).to be < 1.0
    z = c.random(:normal, [n], :f32, 11, 0)[0].to_numo
    expect(z.mean.abs).to be < 0.01
    expect((z.stddev - 1).abs).to be < 0.01
    expect((Numo::DFloat.cast(z)**4).mean).to be_within(0.1).of(3.0)
    expect(c.random(:bernoulli, [n], :f32, 11, 0, 0.25)[0].to_numo.mean).to be_within(0.005).of(0.25)
  end

  it "refuses bad arguments" do
    expect { c.random(:gamma, [2], :f32, 0, 0) }.to raise_exception(ArgumentError, message: be =~ /unknown/)
    expect { c.random(:uniform, [2], :i32, 0, 0) }.to raise_exception(ArgumentError, message: be =~ /f32 or f64/)
    expect { c.random(:bernoulli, [2], :f32, 0, 0, 1.5) }.to raise_exception(ArgumentError, message: be =~ /p must be/)
    expect { c.random(:bernoulli, [2], :f32, 0, 0) }.to raise_exception(TypeError)
    expect { c.random(:uniform, [2], :f32, 0, 0, 0.5) }.to raise_exception(ArgumentError, message: be =~ /only for/)
    expect { c.random(:uniform, [2], :f32, -1, 0) }.to raise_exception(ArgumentError, message: be =~ /key/)
    expect { c.random(:uniform, [2], :f32, 0, 2**64) }.to raise_exception(ArgumentError, message: be =~ /counter/)
    expect { c.random(:uniform, [2], :f32, 0.5, 0) }.to raise_exception(TypeError)
  end
end
