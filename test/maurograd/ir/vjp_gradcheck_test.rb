require "ir_gradcheck"

# Every gradient rule, checked against finite differences of its op: the
# rules run through IR.vjp and the interpreter, on the CPU and Ruby
# backends (the cases are IRGradCheck.cases).
describe "IR gradient rules against finite differences" do
  include IRGradCheck

  cases = IRGradCheck.cases

  %i[cpu ruby].each do |backend|
    cases.each_with_index do |(name, inputs, attrs, dtype), i|
      dtype ||= :f64
      it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} (#{dtype}, #{backend})".squeeze(" ") do
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dtype, (100 * i) + j) }
        ir_gradcheck(ir_function(name, arrays, attrs), arrays, backend: backend)
      end
    end
  end

  it "differentiates a function that uses values several times" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(3, 4), w: ir.f64(4, 2), b: ir.f64(2)) do |bld, x, w, bias|
      h = bld.tanh(bld.add(bld.matmul(x, w), bias))
      bld.reduce_sum(bld.mul(bld.log_softmax(h), h), axes: 1)
    end
    ir_gradcheck(f, [ir_input([3, 4], :normal, :f64, 1), ir_input([4, 2], :normal, :f64, 2), ir_input([2], :normal, :f64, 3)])
  end

  it "differentiates its own gradients (second derivatives)" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(3), w: ir.f64(3)) do |bld, x, w|
      bld.reduce_sum(bld.mul(bld.logistic(bld.mul(x, w)), bld.exp(x)))
    end
    df = ir.vjp(f)
    inputs = [ir_input([3], :normal, :f64, 1), ir_input([3], :normal, :f64, 2), Numo::DFloat.cast(1.0)]
    ir_gradcheck(df, inputs)
  end

  it "gives zeros to parameters no gradient reaches, and none through integers" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(2), unused: ir.f64(3), i: ir.i32(2)) do |bld, x, _unused, i|
      bld.mul(x, bld.cast(i, dtype: :f64))
    end
    dx, dunused, di = run_cpu(ir.vjp(f), [Numo::DFloat[1, 2], Numo::DFloat[1, 2, 3], Numo::Int32[3, 4], Numo::DFloat[1, 1]])
    expect(numo(dx)).to be == Numo::DFloat[3, 4]
    expect(numo(dunused)).to be == Numo::DFloat.zeros(3)
    expect(numo(di)).to be == Numo::Int32.zeros(2)
  end
end
