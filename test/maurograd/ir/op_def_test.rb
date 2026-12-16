describe Maurograd::IR::OpDef do
  let(:ir) { Maurograd::IR }
  let(:registry) { Maurograd::IR::Registry.new }

  def expect_argument_error(message, &block)
    expect(&block).to raise_exception(ArgumentError, message: be == message)
  end

  describe "attributes" do
    let(:op) do
      registry.define(:toy) do
        operands :x
        attribute :axes, :axes, default: nil
        attribute :axis, :axis, default: -1
        attribute :flag, :boolean, default: false
        attribute :count, :integer, default: 1
        attribute :scale, :numeric, default: 1.0
        attribute :to, :dtype, default: :f32
        attribute :size, :shape, default: []
        attribute :perm, :perm, default: [0, 1, 2]
        attribute :needed, :integer
        infer { |x, **| x }
      end
    end
    let(:types) { [ir.f32(2, 3, 4)] }

    it "fills in defaults and normalizes, in declaration order" do
      attrs = op.normalize_attrs(types, {needed: 7})
      expect(attrs).to be == {axes: [0, 1, 2], axis: 2, flag: false, count: 1, scale: 1.0, to: :f32, size: [], perm: [0, 1, 2], needed: 7}
      expect(attrs.keys).to be == op.attributes.keys
    end

    it "normalizes axes: an Integer, negative axes, any order" do
      expect(op.normalize_attrs(types, {needed: 0, axes: -1})[:axes]).to be == [2]
      expect(op.normalize_attrs(types, {needed: 0, axes: [2, -3]})[:axes]).to be == [0, 2]
      expect(op.normalize_attrs(types, {needed: 0, axes: []})[:axes]).to be == []
    end

    it "is idempotent" do
      once = op.normalize_attrs(types, {needed: 1, axes: [-1, 0], axis: -2})
      expect(op.normalize_attrs(types, once)).to be == once
    end

    it "reports a missing, unknown or invalid attribute" do
      expect_argument_error("toy: missing attribute needed") { op.normalize_attrs(types, {}) }
      expect_argument_error("toy: unknown attribute bogus") { op.normalize_attrs(types, {needed: 1, bogus: 2}) }
      expect_argument_error("toy: unknown attributes a, b") { op.normalize_attrs(types, {needed: 1, a: 1, b: 2}) }
      {
        {axes: 3} => "toy: attribute axes: axis 3 is out of range for rank 3",
        {axes: [0, -3]} => "toy: attribute axes: repeated axis in [0, -3]",
        {axes: [0.0]} => "toy: attribute axes: axes must be Integers, got 0.0",
        {axis: -4} => "toy: attribute axis: axis -4 is out of range for rank 3",
        {flag: 1} => "toy: attribute flag: must be true or false, got 1",
        {count: 1.5} => "toy: attribute count: must be an Integer, got 1.5",
        {scale: "2"} => "toy: attribute scale: must be an Integer or a Float, got \"2\"",
        {to: :f16} => "toy: attribute to: must be one of f32, f64, i32, got :f16",
        {size: [2, -1]} => "toy: attribute size: must be an Array of non-negative Integers, got [2, -1]",
        {perm: [0, 0, 1]} => "toy: attribute perm: must be a permutation of 0...3, got [0, 0, 1]"
      }.each do |attrs, message|
        expect_argument_error(message) { op.normalize_attrs(types, {needed: 1, **attrs}) }
      end
    end
  end

  describe "inference" do
    let(:op) do
      registry.define(:scale_add) do
        operands :x, :y
        dtypes :float
        infer do |x, y|
          raise ArgumentError, "x and y differ" unless x == y

          x
        end
      end
    end

    it "returns an Array of result types" do
      expect(op.infer([ir.f32(2), ir.f32(2)], {})).to be == [ir.f32(2)]
    end

    it "checks the operand count and dtypes, and prefixes the rule's errors with the op's name" do
      expect_argument_error("scale_add: expects 2 operands (x, y), got 1") { op.infer([ir.f32(2)], {}) }
      expect_argument_error("scale_add: expects floating-point operands, got i32[2]") { op.infer([ir.f32(2), ir.i32(2)], {}) }
      expect_argument_error("scale_add: x and y differ") { op.infer([ir.f32(2), ir.f32(3)], {}) }
    end

    it "rejects a rule that does not return Types" do
      bad = registry.define(:bad) { infer { |*| [:f32] } }
      expect { bad.infer([], {}) }.to raise_exception(TypeError, message: be =~ /must return a Type/)
    end

    it "allows several results" do
      split = registry.define(:split2) do
        operands :x
        infer { |x| [x.with_shape([1]), x.with_shape([x.shape[0] - 1])] }
      end
      expect(split.infer([ir.f32(5)], {})).to be == [ir.f32(1), ir.f32(4)]
    end
  end

  describe "definitions" do
    it "records operands, traits, dtypes and rules" do
      op = registry.define(:ident) do
        operands :x
        traits :elementwise, :extension
        traits :elementwise
        infer { |x| x }
        vjp(uses: :output) { |_b, g, _x, _y| [g * 2] }
        decompose { |x| x + 1 }
      end
      expect(op.name).to be == :ident
      expect(op.operand_names).to be == [:x]
      expect(op.traits).to be == [:elementwise, :extension]
      expect(op.trait?(:extension)).to be == true
      expect(op.differentiable?).to be == true
      expect(op.dtypes).to be == :any
      expect(op.vjp_rule.call(nil, 3, nil, nil)).to be == [6]
      expect(op.vjp_uses).to be == :output
      expect(op.decompose_rule.call(1)).to be == 2
      expect(op).to be(:frozen?)
      expect(op.inspect).to be == "#<Maurograd::IR::OpDef ident>"
    end

    it "marks non-differentiable ops" do
      op = registry.define(:mask) do
        traits :non_differentiable
        infer { ir.f32 }
      end
      expect(op.differentiable?).to be == false
    end

    it "rejects bad definitions" do
      expect_argument_error("noinfer: needs an infer rule") { registry.define(:noinfer) { operands :x } }
      expect_argument_error("unknown traits: shiny") { registry.define(:t) { traits :shiny } }
      expect_argument_error("unknown attribute kind :color") { registry.define(:t) { attribute :c, :color } }
      expect_argument_error("attribute a is declared twice") do
        registry.define(:t) do
          attribute :a, :integer
          attribute :a, :integer
        end
      end
      expect_argument_error("unknown dtype constraint :ints") { registry.define(:t) { dtypes :ints } }
      expect_argument_error("operand names must be Symbols, got [\"x\"]") { registry.define(:t) { operands "x" } }
      expect_argument_error("op names must be Symbols, got \"t\"") { registry.define("t") { infer { ir.f32 } } }
    end
  end
end

describe Maurograd::IR::Registry do
  let(:registry) { Maurograd::IR::Registry.new }
  let(:ir) { Maurograd::IR }

  it "registers, finds and lists ops" do
    a = registry.define(:a) { infer { ir.f32 } }
    b = registry.define(:b) { infer { ir.f32 } }
    expect(registry.fetch(:a)).to be(:equal?, a)
    expect(registry[:b]).to be(:equal?, b)
    expect(registry[:c]).to be == nil
    expect(registry.key?(:a)).to be == true
    expect(registry.names).to be == [:a, :b]
    expect(registry.size).to be == 2
    expect(registry.to_a).to be == [a, b]
    expect(registry.each.to_a).to be == [a, b]
  end

  it "refuses to redefine an op, and to fetch an unknown one" do
    registry.define(:a) { infer { ir.f32 } }
    expect { registry.define(:a) { infer { ir.f32 } } }.to raise_exception(ArgumentError, message: be == "op a is already defined")
    expect { registry.fetch(:zz) }.to raise_exception(KeyError, message: be == "unknown op :zz")
  end

  it "holds maurograd's ops in IR.registry" do
    expect(ir.registry.fetch(:add)).to be_a(ir::OpDef)
  end
end
