require "maurograd"

# The CPU reduce_sum kernel sums a bias's gradient (every axis but the
# channels of an f32 [N, C, ...] array) in C: against Numo in double.
describe "CPU reduce_sum over every axis but the channels" do
  let(:kernels) { Maurograd::Backends::CPU::Kernels }

  [[2, 3, 4, 5], [3, 2, 17], [1, 4, 3, 3, 3], [128, 6, 28, 28], [2, 3, 1, 1], [0, 3, 2, 2], [2, 0, 3]].each do |shape|
    it "matches Numo for #{shape}, with and without keepdims" do
      x = Numo::SFloat.new(*shape).rand_norm
      axes = [0, *2...shape.size]
      want = shape.include?(0) ? Numo::DFloat.zeros(shape[1]) : Numo::DFloat.cast(x).sum(axis: axes)
      got = kernels.reduce_sum(x, axes, false)
      expect(got).to be_a(Numo::SFloat)
      expect(got.shape).to be == [shape[1]]
      expect((got - want).abs.max.to_f).to be <= 1e-6 * [want.abs.max.to_f, 1].max unless got.empty?
      expect(kernels.reduce_sum(x, axes, true).shape).to be == [1, shape[1], *[1] * (shape.size - 2)]
    end
  end

  it "takes non-contiguous inputs, and leaves other reductions to Numo" do
    x = Numo::SFloat.new(2, 5, 4, 3).rand_norm.transpose(0, 3, 1, 2)
    expect((kernels.reduce_sum(x, [0, 2, 3], false) - x.sum(axis: [0, 2, 3])).abs.max).to be < 1e-5
    y = Numo::SFloat.new(2, 3, 4).rand_norm
    expect((kernels.reduce_sum(y, [0, 1], false) - y.sum(axis: [0, 1])).abs.max).to be < 1e-5
    expect(kernels.reduce_sum(Numo::DFloat.new(2, 3, 4).rand_norm, [0, 2], false)).to be_a(Numo::DFloat)
  end
end
