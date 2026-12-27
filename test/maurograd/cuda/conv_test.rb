require "maurograd"
require "ir_kernel_check"
require "cuda_tests"

# Convolution and pooling on the GPU, against the CPU's kernels.
describe "CUDA convolution and pooling" do
  include IRKernelCheck
  include CUDATests

  def kernels = cuda::Kernels

  def lib = Maurograd::CUDA

  # An array of small integers, on the CPU: ties for pooling.
  def integers(shape, dtype, seed)
    rng = Random.new(seed)
    Maurograd::CPU.from_binary(Array.new(shape.reduce(1, :*)) { rng.rand(-9..9) }.pack((dtype == :f32) ? "f*" : "d*"), dtype, shape)
  end

  def normals(shape, seed) = Maurograd::CPU::Generator.new(seed).normal(shape, :f64)

  # A convolution's results: [the GPU's in the dtype, copied, the CPU's in
  # f64]. Of normal draws, as small integers would be exact even in the
  # reduced precision (TF32) cuDNN uses unless told not to.
  def convolved(name, arrays, dtype, *attrs)
    got = kernels.public_send(name, *arrays.map { |a| cuda.from(Maurograd::CPU.cast(a, dtype)) }, *attrs).to_host
    expect(got.dtype).to be == dtype
    [got, cpu::Kernels.public_send(name, *arrays, *attrs)]
  end

  # The kernel's results on both backends: [the GPU's, copied, the CPU's].
  def both(name, arrays, *attrs)
    [kernels.public_send(name, *arrays.map { |a| cuda.from(a) }, *attrs).to_host, cpu::Kernels.public_send(name, *arrays, *attrs)]
  end

  # [x's shape, Cout, kernel, stride, padding]
  windows = [
    [[2, 3, 8, 8], 4, [3, 3], 1, 1], [[2, 3, 9, 7], 4, [3, 3], 2, 0], [[1, 1, 5, 5], 1, [5, 5], 1, 0],
    [[3, 2, 6, 10], 5, [2, 3], 3, 2], [[2, 4, 7, 7], 8, [1, 1], 1, 0], [[2, 4, 7, 7], 3, [1, 1], 2, 1],
    [[1, 2, 1, 9], 2, [1, 4], 1, 0], [[1, 2, 3, 3], 2, [2, 2], 1, 4], [[4, 16, 28, 28], 32, [5, 5], 1, 2],
    [[2, 2, 5, 5], 2, [2, 2], 5, 0], [[8, 6, 14, 14], 16, [5, 5], 1, 0], [[8, 6, 14, 14], 16, [5, 5], 1, 2],
    [[8, 32, 16, 16], 64, [3, 3], 1, 1], [[8, 32, 16, 16], 64, [3, 3], 2, 1], [[8, 32, 16, 16], 64, [1, 1], 1, 0], [[0, 2, 5, 5], 3, [3, 3], 1, 1]
  ]

  windows.each do |x_shape, cout, kernel, stride, padding|
    %i[f32 f64].each do |dtype|
      it "convolves #{dtype}#{x_shape} with #{cout} #{kernel.join("x")} kernels, stride #{stride}, padding #{padding}, and back" do
        needs_cudnn
        x = normals(x_shape, 1)
        w = normals([cout, x_shape[1], *kernel], 2)
        y, want = convolved(:conv2d, [x, w], dtype, stride, padding)
        expect(y.shape).to be == want.shape
        # (With 3x3 kernels f32 may go through Winograd's, which rounds more.)
        tolerance = if dtype == :f64 then 1e-14
        else (kernel == [3, 3]) ? 2e-5 : 2e-6
        end
        expect(rel_err(y, want)).to be < tolerance

        g = normals(want.shape, 3)
        dw, want = convolved(:conv2d_weight_grad, [x, g], dtype, kernel, stride, padding)
        expect(dw.shape).to be == want.shape
        expect(rel_err(dw, want)).to be < tolerance

        output_padding = [0, 1].map { |i| x_shape[2 + i] - (((g.shape[2 + i] - 1) * stride) - (2 * padding) + kernel[i]) }
        dx, want = convolved(:conv_transpose2d, [g, w], dtype, stride, padding, output_padding)
        expect(dx.shape).to be == x_shape
        expect(rel_err(dx, want)).to be < tolerance
      end

      it "pools #{dtype}#{x_shape} over #{kernel.join("x")}, stride #{stride}, padding #{padding}, and back, bit for bit" do
        # Few values, so that windows have ties; and some that aren't finite.
        x = integers(x_shape, dtype, 4)
        special = Maurograd::CPU::Generator.new(5).normal(x_shape, dtype)
        special = cpu.log(special) # NaN for the negative ones
        [x, special].each do |a|
          y, want = both(:maxpool2d, [a], kernel, stride, padding)
          expect(y.shape).to be == want.shape
          expect(bits(y)).to be == bits(want)
          g = Maurograd::CPU::Generator.new(6).normal(want.shape, dtype)
          dx, want = both(:maxpool2d_grad, [g, a], kernel, stride, padding)
          expect(dx.shape).to be == x_shape
          expect(bits(dx)).to be == bits(want)
        end
      end
    end
  end

  it "takes views" do
    x = cuda.from(integers([5, 6, 7, 3], :f32, 1))
    view = lib.transpose(x, [3, 0, 1, 2]) # [3, 5, 6, 7]
    copy = cuda.from(view.to_host)
    expect(kernels.maxpool2d(view, [2, 2], 2, 0)).to be == kernels.maxpool2d(copy, [2, 2], 2, 0)
    needs_cudnn
    w = cuda.from(integers([5, 4, 3, 3], :f32, 2))
    expect(kernels.conv2d(view, lib.transpose(w, [1, 0, 2, 3]), 1, 1)).to be == kernels.conv2d(copy, cuda.from(lib.transpose(w, [1, 0, 2, 3]).to_host), 1, 1)
  end

  it "gives the same bits at every run" do
    needs_cudnn
    x, w = [[16, 32, 28, 28], [64, 32, 3, 3]].each_with_index.map { |s, i| cuda.from(Maurograd::CPU::Generator.new(i).normal(s, :f32)) }
    y = kernels.conv2d(x, w, 1, 1)
    want = [kernels.conv2d(x, w, 1, 1), kernels.conv2d_weight_grad(x, y, [3, 3], 1, 1), kernels.conv_transpose2d(y, w, 1, 1, [0, 0])].map(&:to_host)
    10.times do
      again = [kernels.conv2d(x, w, 1, 1), kernels.conv2d_weight_grad(x, y, [3, 3], 1, 1), kernels.conv_transpose2d(y, w, 1, 1, [0, 0])]
      expect(again.map(&:to_host) == want).to be == true
    end
  end

  it "forgets old plans, not wrongly" do
    needs_cudnn
    w = cuda.from(integers([1, 1, 1, 1], :f64, 1))
    x = cuda.from(integers([1, 1, 1, 1100], :f64, 2))
    (1..1100).each { |n| kernels.conv2d(lib.slice(x, 3, 0, n), w, 1, 0) }
    y, want = [kernels.conv2d(lib.slice(x, 3, 0, 7), w, 1, 0).to_host, both(:conv2d, [lib.slice(x, 3, 0, 7).to_host, w.to_host], 1, 0).last]
    expect(y).to be == want
  end

  it "hands pooling's argmax to its gradient, for the same input and window" do
    x = cuda.from(integers([2, 3, 6, 6], :f32, 1))
    y, saved = kernels.maxpool2d_saving(x, [2, 2], 2, 0)
    expect(kernels.maxpool2d_grad_using(saved, y, x, [2, 2], 2, 0)).to be == kernels.maxpool2d_grad(y, x, [2, 2], 2, 0)
    expect(kernels.maxpool2d_grad_using(saved, y, x, [2, 2], 1, 0)).to be_nil
    expect(kernels.maxpool2d_grad_using(saved, y, x + 1, [2, 2], 2, 0)).to be_nil
  end

  it "raises ArgumentError for arguments that don't go together" do
    x = cuda.from(integers([1, 2, 4, 4], :f32, 1))
    w = cuda.from(integers([3, 2, 2, 2], :f32, 1))
    rejects = ->(message, &block) { expect(&block).to raise_exception(ArgumentError, message: be =~ message) }
    rejects.call(/larger than the padded input/) { kernels.maxpool2d(x, [5, 2], 1, 0) }
    rejects.call(/stride must be positive/) { kernels.maxpool2d(x, [2, 2], 0, 0) }
    rejects.call(/f32 or f64/) { kernels.maxpool2d(kernels.cast(x, :i32), [2, 2], 1, 0) }
    rejects.call(/must have shape/) { kernels.maxpool2d_grad(x, x, [2, 2], 1, 0) }
    needs_cudnn
    rejects.call(/channels/) { kernels.conv2d(x, lib.transpose(w, [1, 0, 2, 3]), 1, 0) }
    rejects.call(/larger than the padded input/) { kernels.conv2d(lib.slice(x, 2, 0, 1), w, 1, 0) }
    rejects.call(/dtypes differ/) { kernels.conv2d(x, kernels.cast(w, :f64), 1, 0) }
    rejects.call(/stride must be positive/) { kernels.conv2d(x, w, 0, 0) }
    rejects.call(/f32 or f64/) { kernels.conv2d(kernels.cast(x, :i32), kernels.cast(w, :i32), 1, 0) }
    rejects.call(/doesn't match/) { kernels.conv2d_weight_grad(x, x, [2, 2], 1, 0) }
    rejects.call(/output_padding/) { kernels.conv_transpose2d(x, lib.reshape(w, [2, 3, 2, 2]), 1, 0, [1, 0]) }
  end
end
