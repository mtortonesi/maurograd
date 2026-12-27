require "maurograd"
require "cross_backend"
require "cuda_tests"

# The CUDA backend in use: tensors on it, and the cross-backend tests
# against the CPU backend (fixtures/cross_backend.rb).
describe "CUDA backend" do
  include CUDATests

  # The core ops without a kernel, until the backend is complete: a test
  # that fails for want of one of these is skipped, and no other, but for
  # the convolutions where the extension is built without cuDNN.
  missing = %i[solve inv logdet]
  convolutions = %i[conv2d conv_transpose2d conv2d_weight_grad]

  define_method(:around) do |&block|
    super(&block)
  rescue NotImplementedError => e
    known = Maurograd::CUDA.cudnn_version ? missing : missing + convolutions
    raise unless known.any? { |name| e.message.match?(/\bno (kernel for )?#{name}\b/) }

    @__assertions__.skip(e.message)
  end

  it "has a kernel for every op, but those it is known to miss" do
    # (An op with a decomposition runs as that.)
    without = Maurograd::IR.registry.each.reject { |op| op.decompose_rule || cuda::Kernels.respond_to?(op.name) }
    expect(without.map(&:name).sort).to be == missing.sort
  end

  it "keeps tensors on the GPU" do
    t = Maurograd::Tensor.new([[1, 2], [3, 4]], backend: :cuda)
    expect(t.data).to be_a(Maurograd::CUDA::Array)
    expect(t.device).to be == :cuda
    expect(t.sum.item).to be == 10.0
    t.to(:cpu)
    expect(t.data).to be_a(Maurograd::CPU::Array)
  end

  it "draws the numbers the CPU backend draws, from the same seed" do
    draws = %i[cpu cuda].map do |b|
      Maurograd.seed!(30)
      [Maurograd.randn(20, backend: b), Maurograd.rand(4, 5, backend: b)].map(&:to_host)
    end
    expect(draws[1]).to be == draws[0]
  end

  it "runs compiled functions" do
    x = Maurograd::Tensor.new([1.0, 2.0, 3.0], backend: :cuda)
    f = Maurograd.compile { |a| ((a * 2.0).tanh + a).sum }
    expect(f.call(x).item).to be == ((x * 2.0).tanh + x).sum.item
  end

  it "finds values that aren't finite" do
    [[[1.0, 2.0], true], [[1.0, Float::NAN], false], [[-Float::INFINITY, 1.0], false], [[], true]].each do |values, finite|
      expect(cuda.all_finite?(cuda.from(values))).to be == finite
    end
  end

  include_context CrossBackend, :cuda
end
