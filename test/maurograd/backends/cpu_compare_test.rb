require "maurograd"

# The CPU's greater / greater_equal kernels: a C kernel for f32 operands of
# the same shape or with a single-element side, Numo otherwise. Both must
# agree with Numo's comparisons, ties included.
describe "CPU comparison kernels" do
  let(:k) { Maurograd::Backends::CPU::Kernels }

  def numo(a, b, or_equal) = (or_equal ? a.ge(b) : a.gt(b)).then { |bits| a.class.cast(bits) }

  [
    ["same shape", [2, 3], [2, 3]],
    ["a scalar right side", [2, 3], []],
    ["a single-element right side", [2, 3], [1, 1]],
    ["a scalar left side", [], [4]],
    ["broadcasting shapes (Numo)", [2, 3], [3]],
    ["a single-element side of higher rank (Numo)", [3], [1, 1]]
  ].each do |label, shape_a, shape_b|
    it "agrees with Numo for #{label}" do
      rng = Random.new(shape_a.size * 10 + shape_b.size)
      draw = lambda do |shape|
        values = Numo::SFloat.cast(Array.new(shape.reduce(1, :*)) { rng.rand(-2..2).to_f })
        shape.empty? ? Numo::SFloat.cast(values[0]) : values.reshape(*shape)
      end
      a, b = draw.call(shape_a), draw.call(shape_b)
      [false, true].each do |or_equal|
        got = or_equal ? k.greater_equal(a, b) : k.greater(a, b)
        want = numo(a, b, or_equal)
        expect(got.class).to be == Numo::SFloat
        expect(got.shape).to be == want.shape
        expect(got).to be == want
      end
    end
  end

  it "takes strided views, and leaves f64 to Numo" do
    a = Numo::SFloat.new(3, 4).seq.transpose
    expect(k.greater(a, Numo::SFloat.cast(5))).to be == numo(a, Numo::SFloat.cast(5), false)
    d = Numo::DFloat[1, 2, 3]
    expect(k.greater(d, Numo::DFloat.cast(2))).to be == Numo::DFloat[0, 0, 1]
  end
end
