describe "Maurograd::IR.vjp" do
  let(:ir) { Maurograd::IR }

  it "adds a cotangent parameter per result, and returns a gradient per parameter" do
    f = ir::Builder.function(:f, x: ir.f32(2), y: ir.f32(2)) { |b, x, y| [b.mul(x, y), b.neg(x)] }
    df = ir.vjp(f)
    expect(df.name).to be == :f_vjp
    expect(df.params.map(&:type)).to be == [ir.f32(2)] * 4
    expect(df.returns.map(&:type)).to be == [ir.f32(2)] * 2
    dx, dy = ir::Interpreter.run(df, [Numo::SFloat[1, 2], Numo::SFloat[3, 4], Numo::SFloat[1, 1], Numo::SFloat[10, 10]], backend: :cpu)
    expect(dx).to be == Numo::SFloat[3 - 10, 4 - 10]
    expect(dy).to be == Numo::SFloat[1, 2]
  end

  it "passes several results' gradients to a rule as an Array, with zeros for unused results" do
    registry = ir::Registry.new
    seen = []
    registry.define(:split2) do
      operands :x
      infer { |x| [x, x] }
      vjp do |b, gs, x|
        seen << gs.size
        [b.add(*gs)]
      end
    end
    registry.define(:add) do
      operands :lhs, :rhs
      infer { |lhs, _| lhs }
      vjp { |_b, g, _l, _r| [g, g] }
    end
    registry.define(:constant) do
      attribute :value, :numeric
      attribute :dtype, :dtype
      traits :non_differentiable
      infer { |dtype:, **| ir::Type.new([], dtype) }
    end
    registry.define(:broadcast_to) do
      operands :x
      attribute :shape, :shape
      infer { |x, shape:| x.with_shape(shape) }
    end
    f = ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.split2(x).first }
    df = ir.vjp(f)
    expect(seen).to be == [2]
    expect(df.body.map(&:name)).to be(:include?, :broadcast_to)
  end

  it "passes the results to rules that use them" do
    f = ir::Builder.function(:f, x: ir.f64(3)) { |b, x| b.exp(x) }
    df = ir.vjp(f)
    exp_values = df.body.select { |o| o.name == :exp }
    expect(exp_values.size).to be == 1 # the rule reuses the forward's result
  end

  it "differentiates ops without a rule through their decomposition" do
    f = ir::Builder.function(:f, g: ir.f64(2, 2, 1, 1), x: ir.f64(2, 2, 1, 1), gamma: ir.f64(2)) do |b, g, x, gamma|
      b.batchnorm2d_grad(g, x, gamma).first
    end
    df = ir.vjp(f)
    expect(df.body.map(&:name)).not.to be(:include?, :batchnorm2d_grad)
  end

  it "refuses an op on a gradient's path with neither a rule nor a decomposition" do
    f = ir::Builder.function(:f, g: ir.f32(1, 1, 1, 1), x: ir.f32(1, 1, 2, 2)) do |b, g, x|
      b.maxpool2d_grad(g, x, kernel: [2, 2], stride: 2)
    end
    expect { ir.vjp(f) }.to raise_exception(NotImplementedError, message: be == "maxpool2d_grad has no gradient rule")
  end

  it "ignores non-differentiable ops" do
    f = ir::Builder.function(:f, x: ir.f32(2), y: ir.f32(2)) { |b, x, y| b.mul(x, b.greater(x, y)) }
    dx, dy = ir::Interpreter.run(ir.vjp(f), [Numo::SFloat[1, 5], Numo::SFloat[2, 2], Numo::SFloat[1, 1]], backend: :cpu)
    expect(dx).to be == Numo::SFloat[0, 1]
    expect(dy).to be == Numo::SFloat[0, 0]
  end

  it "rejects a rule that gives gradients of the wrong types" do
    registry = ir::Registry.new
    registry.define(:bad) do
      operands :x
      infer { |x| x }
      vjp { |_b, g, _x| [g, g] }
    end
    f = ir::Builder.function(:f, registry: registry, x: ir.f32(2)) { |b, x| b.bad(x) }
    expect { ir.vjp(f) }.to raise_exception(ir::Error, message: be == "the gradient rule of bad gives f32[2], f32[2], for operands f32[2]")
  end

  it "sums gradients back to broadcast operands' shapes" do
    b = ir::Builder.new
    g = b.param(ir.f32(2, 3, 4))
    expect(ir.sum_to(b, g, [3, 1]).type).to be == ir.f32(3, 1)
    expect(ir.sum_to(b, g, [4]).type).to be == ir.f32(4)
    expect(ir.sum_to(b, g, []).type).to be == ir.f32
    expect(ir.sum_to(b, g, [2, 3, 4])).to be == g
  end
end
