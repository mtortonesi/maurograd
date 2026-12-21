describe "IR elementwise ops" do
  let(:ir) { Maurograd::IR }

  def infer(name, types, **attrs)
    op = Maurograd::IR.registry.fetch(name)
    op.infer(types, op.normalize_attrs(types, attrs))
  end

  it "gives unary ops the operand's type" do
    %i[neg abs exp log log1p sqrt tanh logistic sin cos].each do |name|
      expect(infer(name, [ir.f32(2, 3)])).to be == [ir.f32(2, 3)]
      expect(infer(name, [ir.f64])).to be == [ir.f64]
    end
    expect(infer(:pow, [ir.f32(4)], exponent: 2)).to be == [ir.f32(4)]
    expect(infer(:pow, [ir.f64(4)], exponent: -1.5)).to be == [ir.f64(4)]
  end

  it "lets neg and abs take integers, but not the math functions" do
    expect(infer(:neg, [ir.i32(3)])).to be == [ir.i32(3)]
    expect(infer(:abs, [ir.i32(3)])).to be == [ir.i32(3)]
    %i[exp log log1p sqrt tanh logistic sin cos].each do |name|
      expect { infer(name, [ir.i32(3)]) }.to raise_exception(ArgumentError, message: be == "#{name}: expects floating-point operands, got i32[3]")
    end
  end

  it "requires pow's exponent, as a number" do
    expect { infer(:pow, [ir.f32(4)]) }.to raise_exception(ArgumentError, message: be == "pow: missing attribute exponent")
    expect { infer(:pow, [ir.f32(4)], exponent: [2]) }.to raise_exception(ArgumentError, message: be =~ /pow: attribute exponent: must be an Integer or a Float/)
  end

  it "broadcasts binary ops and comparisons" do
    %i[add sub mul div maximum minimum greater greater_equal].each do |name|
      expect(infer(name, [ir.f32(2, 3), ir.f32(3)])).to be == [ir.f32(2, 3)]
      expect(infer(name, [ir.f32(2, 1, 4), ir.f32(3, 1)])).to be == [ir.f32(2, 3, 4)]
      expect(infer(name, [ir.f64, ir.f64(5)])).to be == [ir.f64(5)]
      expect { infer(name, [ir.f32(2, 3), ir.f32(2)]) }.to raise_exception(ArgumentError, message: be == "#{name}: cannot broadcast f32[2,3] with f32[2]")
      expect { infer(name, [ir.f32(3), ir.f64(3)]) }.to raise_exception(ArgumentError, message: be == "#{name}: operand dtypes differ: f32[3], f64[3]")
      expect { infer(name, [ir.f32(3)]) }.to raise_exception(ArgumentError, message: be == "#{name}: expects 2 operands (lhs, rhs), got 1")
    end
  end

  it "keeps integer arithmetic, except division" do
    expect(infer(:add, [ir.i32(2), ir.i32(2)])).to be == [ir.i32(2)]
    expect { infer(:div, [ir.i32(2), ir.i32(2)]) }.to raise_exception(ArgumentError, message: be == "div: expects floating-point operands, got i32[2]")
  end

  it "has the right traits" do
    op = ->(name) { Maurograd::IR.registry.fetch(name) }
    expect(%i[add mul maximum minimum].all? { |n| op.call(n).trait?(:commutative) }).to be == true
    expect(%i[sub div greater greater_equal].any? { |n| op.call(n).trait?(:commutative) }).to be == false
    expect(%i[greater greater_equal].map { |n| op.call(n).differentiable? }).to be == [false, false]
    expect(%i[add exp pow greater].all? { |n| op.call(n).trait?(:elementwise) }).to be == true
    expect(op.call(:exp).trait?(:broadcasting)).to be == false
  end
end
