require "maurograd"

# The C im2col and col2im (which the convolution kernels share) against
# plain loops, on the shapes where their per-row ranges of kernel columns
# matter: padding wider than the kernel (windows entirely in the padding),
# strides longer than the kernel (input cells no window reads), kernels
# as wide as the padded input, and rectangular ones.
describe "The C im2col and col2im at the edges" do
  # [N * OH * OW, C * KH * KW], padding cells as zeros.
  def reference_im2col(x, kh, kw, stride, pad)
    n, c, h, w = x.shape
    oh = (h + 2 * pad - kh) / stride + 1
    ow = (w + 2 * pad - kw) / stride + 1
    col = Numo::SFloat.zeros(n * oh * ow, c * kh * kw)
    n.times do |b|
      oh.times do |oy|
        ow.times do |ox|
          row = (b * oh + oy) * ow + ox
          c.times do |ch|
            kh.times do |ky|
              kw.times do |kx|
                iy = oy * stride - pad + ky
                ix = ox * stride - pad + kx
                next unless iy.between?(0, h - 1) && ix.between?(0, w - 1)

                col[row, (ch * kh + ky) * kw + kx] = x[b, ch, iy, ix]
              end
            end
          end
        end
      end
    end
    col
  end

  # The adjoint: <im2col(x), dcol> = <x, col2im(dcol)> for every x.
  def reference_col2im(dcol, shape, kh, kw, stride, pad)
    n, c, h, w = shape
    oh = (h + 2 * pad - kh) / stride + 1
    ow = (w + 2 * pad - kw) / stride + 1
    dx = Numo::DFloat.zeros(*shape)
    n.times do |b|
      oh.times do |oy|
        ow.times do |ox|
          row = (b * oh + oy) * ow + ox
          c.times do |ch|
            kh.times do |ky|
              kw.times do |kx|
                iy = oy * stride - pad + ky
                ix = ox * stride - pad + kx
                next unless iy.between?(0, h - 1) && ix.between?(0, w - 1)

                dx[b, ch, iy, ix] += dcol[row, (ch * kh + ky) * kw + kx]
              end
            end
          end
        end
      end
    end
    dx
  end

  [
    # [shape [N, C, H, W], kh, kw, stride, pad]
    [[2, 3, 5, 6], 3, 3, 1, 1],
    [[1, 2, 4, 4], 2, 2, 1, 3],   # padding wider than the kernel
    [[2, 1, 7, 5], 2, 2, 3, 0],   # stride longer than the kernel
    [[1, 2, 3, 3], 5, 5, 1, 1],   # kernel as wide as the padded input
    [[2, 2, 6, 5], 3, 1, 2, 2],   # rectangular, stride 2, padding
    [[1, 1, 1, 9], 1, 4, 2, 1]    # one row
  ].each do |shape, kh, kw, stride, pad|
    it "matches plain loops for #{shape}, kernel #{kh}x#{kw}, stride #{stride}, padding #{pad}" do
      Maurograd.seed!(5)
      x = Numo::SFloat.new(*shape).rand_norm
      col = Maurograd::Ext.im2col(x, kh, kw, stride, pad)
      expect(col).to be == reference_im2col(x, kh, kw, stride, pad)

      dcol = Numo::SFloat.new(*col.shape).rand_norm
      dx = Maurograd::Ext.col2im(dcol, shape, kh, kw, stride, pad)
      expect((dx - reference_col2im(dcol, shape, kh, kw, stride, pad)).abs.max).to be < 1e-5
    end
  end

  it "makes the convolution's backward raise on a non-finite gradient, wherever it is" do
    x = Numo::SFloat.new(1, 2, 5, 5).rand_norm
    w = Numo::SFloat.new(3, 2, 3, 3).rand_norm
    # 27 elements: the last one is in the tail after the blocks of 8.
    [0, 13, 26].product([Float::NAN, Float::INFINITY, -Float::INFINITY]).each do |i, bad|
      g = Numo::SFloat.new(1, 3, 3, 3).rand_norm
      g[i] = bad
      [[true, false, false], [false, true, false], [false, false, true]].each do |flags|
        expect { Maurograd::Ext.conv2d_backward(x, w, g, 1, 0, *flags, {}) }
          .to raise_exception(RuntimeError, message: be =~ /NaN\/Inf/)
      end
    end
    expect { Maurograd::Ext.conv2d_backward(x, w, Numo::SFloat.new(1, 3, 3, 3).rand_norm, 1, 0, true, true, true, {}) }
      .not.to raise_exception
  end
end
