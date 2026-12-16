describe "IR reduction ops" do
  let(:ir) { Maurograd::IR }

  def build(name, type, **attrs)
    Maurograd::IR::Builder.function(:f, x: type) { |b, x| b.public_send(name, x, **attrs) }.body.first
  end

  %i[reduce_sum reduce_max].each do |name|
    it "#{name} reduces every axis by default" do
      operation = build(name, ir.f32(2, 3, 4))
      expect(operation.attrs).to be == {axes: [0, 1, 2], keepdims: false}
      expect(operation.results.first.type).to be == ir.f32
    end

    it "#{name} reduces the given axes, with or without keepdims" do
      {
        [1, false] => [2, 4],
        [-1, false] => [2, 3],
        [[0, 2], false] => [3],
        [[2, 0], true] => [1, 3, 1],
        [nil, true] => [1, 1, 1],
        [[], false] => [2, 3, 4]
      }.each do |(axes, keepdims), shape|
        operation = build(name, ir.f64(2, 3, 4), axes: axes, keepdims: keepdims)
        expect(operation.results.first.type).to be == ir.f64(*shape)
      end
    end

    it "#{name} normalizes its axes, so that equal reductions print and compare equal" do
      a = build(name, ir.f32(2, 3), axes: [-1, 0])
      b = build(name, ir.f32(2, 3), axes: [0, 1])
      expect(a).to be == b
      expect(a.to_s).to be == "%1 = #{name} %0 {axes = [0, 1], keepdims = false} : f32[]"
    end

    it "#{name} rejects bad axes" do
      expect { build(name, ir.f32(2, 3), axes: 2) }.to raise_exception(ArgumentError, message: be == "#{name}: attribute axes: axis 2 is out of range for rank 2")
      expect { build(name, ir.f32(2, 3), axes: [1, -1]) }.to raise_exception(ArgumentError, message: be == "#{name}: attribute axes: repeated axis in [1, -1]")
      expect { build(name, ir.f32(2, 3), keepdims: nil) }.to raise_exception(ArgumentError, message: be == "#{name}: attribute keepdims: must be true or false, got nil")
    end
  end
end
