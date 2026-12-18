require "maurograd"

# Dtypes at the Tensor level: operations never convert them (the IR is
# strict), Tensor#cast does it explicitly, and Ruby values with no dtype of
# their own take the tensor's.
describe "Tensor dtypes" do
  let(:x32) { Maurograd::Tensor.new(Numo::SFloat[1, 2]) }
  let(:x64) { Maurograd::Tensor.new(Numo::DFloat[3, 4]) }

  it "rejects operations mixing dtypes" do
    expect { x32 + x64 }.to raise_exception(ArgumentError, message: be == "add: operand dtypes differ: f32[2], f64[2]")
    expect { x32.matmul(Numo::DFloat[[1], [2]]) }.to raise_exception(ArgumentError, message: be =~ /dtypes differ/)
  end

  it "gives Ruby numbers and Arrays the tensor's dtype" do
    expect(numo((x64 * 2).data)).to be == Numo::DFloat[6, 8]
    expect(numo((x64 + [1, 1]).data)).to be == Numo::DFloat[4, 5]
    expect(numo((0.5 * x64).data)).to be == Numo::DFloat[1.5, 2]
    expect((x32 - [1, 1]).dtype).to be == :f32
  end

  it "casts explicitly, and differentiates through the cast" do
    x = Maurograd::Tensor.new(Numo::SFloat[1, 2], requires_grad: true)
    y = x.cast(:f64)
    expect(y.dtype).to be == :f64
    (y * x64).sum.backward
    expect(numo(x.grad)).to be == Numo::SFloat[3, 4]
    expect(numo(Maurograd::Tensor.new(Numo::SFloat[1.7, -2.2]).cast(:i32).data)).to be == Numo::Int32[1, -2]
    expect { x.cast(:f16) }.to raise_exception(ArgumentError, message: be =~ /must be one of f32, f64, i32/)
  end

  it "rejects Floats with integer tensors" do
    i = Maurograd::Tensor.new(Numo::Int32[1, 2])
    expect(numo((i * 3).data)).to be == Numo::Int32[3, 6]
    expect { i * 1.5 }.to raise_exception(ArgumentError)
  end

  it "solves with Maurograd.solve as with Tensor#solve" do
    a = Maurograd::Tensor.new(Numo::SFloat[[2, 0], [0, 4]])
    expect(numo(Maurograd.solve(a, Maurograd::Tensor.new(Numo::SFloat[2, 2])).data)).to be == Numo::SFloat[1, 0.5]
  end
end
