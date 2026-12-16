describe Maurograd::IR::Verifier do
  let(:op) { Data.define(:name) }
  let(:ir) { Maurograd::IR }
  let(:x) { ir::Value.new(0, ir.f32(2)) }
  let(:y) { ir::Value.new(1, ir.f32(2)) }
  let(:z) { ir::Value.new(2, ir.f32(2)) }

  def operation(name, operands, results)
    Maurograd::IR::Operation.new(op: op.new(name), operands: operands, results: results)
  end

  it "accepts a well-formed function, and verify! returns it" do
    w = ir::Value.new(3, ir.f32(2))
    function = ir::Function.new(:f, [x, y], [operation(:add, [x, y], [z]), operation(:mul, [z, x], [w])], [w, z])
    expect(ir::Verifier.errors(function)).to be == []
    expect(ir::Verifier.verify!(function)).to be(:equal?, function)
  end

  it "accepts a function that returns a parameter" do
    expect(ir::Verifier.errors(ir::Function.new(:id, [x], [], [x]))).to be == []
  end

  it "reports a value used before its definition" do
    function = ir::Function.new(:f, [x], [operation(:add, [x, y], [z])], [z])
    expect(ir::Verifier.errors(function)).to be == ["`%2 = add %0, %1 : f32[2]`: %1 is used before it is defined"]
  end

  it "reports a value used in the operation that defines it" do
    function = ir::Function.new(:f, [x], [operation(:add, [x, z], [z])], [z])
    expect(ir::Verifier.errors(function)).to be == ["`%2 = add %0, %2 : f32[2]`: %2 is used before it is defined"]
  end

  it "reports a value defined twice" do
    redefines_param = ir::Function.new(:f, [x, y], [operation(:neg, [x], [y])], [y])
    expect(ir::Verifier.errors(redefines_param)).to be == ["`%1 = neg %0 : f32[2]`: %1 is already defined"]

    same_param = ir::Function.new(:f, [x, x], [], [x])
    expect(ir::Verifier.errors(same_param)).to be == ["parameter %0: %0 is already defined"]
  end

  it "reports a use whose type differs from the definition's" do
    other_x = ir::Value.new(0, ir.f64(2))
    function = ir::Function.new(:f, [x], [operation(:neg, [other_x], [z])], [z])
    expect(ir::Verifier.errors(function)).to be == ["`%2 = neg %0 : f32[2]`: %0 has type f64[2], but was defined as f32[2]"]
  end

  it "reports an operation without results, and an undefined returned value" do
    function = ir::Function.new(:f, [x], [operation(:print, [x], [])], [y])
    expect(ir::Verifier.errors(function)).to be == [
      "` = print %0 : `: defines no result",
      "return: %1 is used before it is defined"
    ]
  end

  it "raises listing every problem from verify!" do
    function = ir::Function.new(:broken, [x], [operation(:add, [x, y], [x])], [z])
    expect { ir::Verifier.verify!(function) }.to raise_exception(
      ir::VerificationError,
      message: be == <<~MSG.chomp
        function @broken is malformed:
          `%0 = add %0, %1 : f32[2]`: %1 is used before it is defined
          `%0 = add %0, %1 : f32[2]`: %0 is already defined
          return: %2 is used before it is defined
      MSG
    )
  end
end

describe "Maurograd::IR::Verifier with registered ops" do
  let(:ir) { Maurograd::IR }
  let(:x) { ir::Value.new(0, ir.f32(2, 3)) }

  def function(op_name, operands, results, **attrs)
    op = Maurograd::IR.registry.fetch(op_name)
    operation = Maurograd::IR::Operation.new(op: op, operands: operands, attrs: attrs, results: results)
    Maurograd::IR::Function.new(:f, [x], [operation], results)
  end

  it "accepts operations the op agrees with" do
    f = function(:reduce_sum, [x], [ir::Value.new(1, ir.f32(3))], axes: [0], keepdims: false)
    expect(ir::Verifier.errors(f)).to be == []
  end

  it "reports attributes that are not normalized" do
    f = function(:reduce_sum, [x], [ir::Value.new(1, ir.f32(3))], axes: 0)
    expect(ir::Verifier.errors(f)).to be == [
      "`%1 = reduce_sum %0 {axes = 0} : f32[3]`: attributes should be {axes = [0], keepdims = false}"
    ]
  end

  it "reports results of the wrong type" do
    f = function(:exp, [x], [ir::Value.new(1, ir.f32(3, 2))])
    expect(ir::Verifier.errors(f)).to be == ["`%1 = exp %0 : f32[3,2]`: results should have type f32[2,3]"]
  end

  it "reports operands the op rejects" do
    f = function(:add, [x], [ir::Value.new(1, ir.f32(2, 3))])
    expect(ir::Verifier.errors(f)).to be == ["`%1 = add %0 : f32[2,3]`: add: expects 2 operands (lhs, rhs), got 1"]
  end
end
