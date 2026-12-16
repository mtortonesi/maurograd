describe Maurograd::IR::Printer do
  let(:op) { Data.define(:name) }
  let(:ir) { Maurograd::IR }

  def value(id, type) = Maurograd::IR::Value.new(id, type)

  def operation(name, operands, results, **attrs)
    Maurograd::IR::Operation.new(op: op.new(name), operands: operands, attrs: attrs, results: results)
  end

  it "prints a function, one operation per line" do
    x, w, b = value(0, ir.f32(32, 128)), value(1, ir.f32(128, 64)), value(2, ir.f32(64))
    mm, sum, zero, out = value(3, ir.f32(32, 64)), value(4, ir.f32(32, 64)), value(5, ir.f32), value(6, ir.f32(32, 64))
    function = ir::Function.new(
      :forward, [x, w, b],
      [
        operation(:matmul, [x, w], [mm]),
        operation(:add, [mm, b], [sum]),
        operation(:constant, [], [zero], value: 0.0),
        operation(:maximum, [sum, zero], [out])
      ],
      [out]
    )

    expect(function.to_s).to be == <<~IR
      func @forward(%0: f32[32,128], %1: f32[128,64], %2: f32[64]) -> f32[32,64] {
        %3 = matmul %0, %1 : f32[32,64]
        %4 = add %3, %2 : f32[32,64]
        %5 = constant {value = 0.0} : f32[]
        %6 = maximum %4, %5 : f32[32,64]
        return %6
      }
    IR
  end

  it "prints attributes after the operands, in order" do
    x, s = value(0, ir.f32(4, 5)), value(1, ir.f32(5))
    text = ir::Printer.operation(operation(:reduce_sum, [x], [s], axes: [0], keepdims: false))
    expect(text).to be == "%1 = reduce_sum %0 {axes = [0], keepdims = false} : f32[5]"
  end

  it "prints Symbols bare, nested Arrays in brackets, the rest as Ruby literals" do
    printer = ir::Printer
    expect(printer.attribute(:f64)).to be == "f64"
    expect(printer.attribute([[0, 1], [2, 2]])).to be == "[[0, 1], [2, 2]]"
    expect(printer.attribute(-1.5)).to be == "-1.5"
    expect(printer.attribute(nil)).to be == "nil"
    expect(printer.attribute("same")).to be == "\"same\""
  end

  it "prints several results, and several or no returned values" do
    x = value(0, ir.f32(3))
    lo, hi = value(1, ir.f32(2)), value(2, ir.f32(1))
    split = ir::Function.new(:split, [x], [operation(:split, [x], [lo, hi], sizes: [2, 1])], [lo, hi])
    expect(split.to_s).to be == <<~IR
      func @split(%0: f32[3]) -> (f32[2], f32[1]) {
        %1, %2 = split %0 {sizes = [2, 1]} : f32[2], f32[1]
        return %1, %2
      }
    IR

    expect(ir::Function.new(:nothing, [], [], []).to_s).to be == <<~IR
      func @nothing() -> () {
        return
      }
    IR
  end
end
