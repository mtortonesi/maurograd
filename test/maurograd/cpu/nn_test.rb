require "maurograd"

# Maurograd::CPU's neural-network kernels (convolution, pooling,
# normalization) in f32 and f64: forwards against Numo f64 references,
# the gradients of the linear ones through adjoint identities (<A x, y> =
# <x, A' y>), the normalizations' by finite differences in f64.
module CPUNNCheck
  TOL = {f32: 3e-5, f64: 1e-12}.freeze
  NUMO = %i[f32 f64].to_h { |dtype| [dtype, NumoInterop.numo_class(dtype)] }.freeze
end

describe "Maurograd::CPU neural-network kernels" do
  let(:c) { Maurograd::CPU }

  def cpu(x) = Maurograd::CPU.from_numo(x)
  def f64(a) = Numo::DFloat.cast(a.is_a?(Maurograd::CPU::Array) ? a.to_numo : a)

  def rand_array(dtype, *shape, seed:)
    rng = Random.new(seed)
    CPUNNCheck::NUMO.fetch(dtype).cast(Array.new(shape.reduce(:*)) { rng.rand(-1.0..1.0) }).reshape(*shape)
  end

  def expect_close(got, want, dtype)
    expect(got.dtype).to be == dtype
    expect(got.shape).to be == want.shape
    scale = [want.abs.max.to_f, 1.0].max
    expect((f64(got) - want).abs.max.to_f).to be <= CPUNNCheck::TOL.fetch(dtype) * scale
  end

  def dot(a, b) = (f64(a) * f64(b)).sum.to_f

  def expect_adjoint(lhs, rhs, dtype)
    expect((lhs - rhs).abs).to be <= CPUNNCheck::TOL.fetch(dtype) * [lhs.abs, rhs.abs, 1.0].max * 10
  end

  # x [N, C, H, W] zero-padded by p on both spatial sides, f64.
  def padded(x, p)
    n, ch, h, w = x.shape
    out = Numo::DFloat.zeros(n, ch, h + (2 * p), w + (2 * p))
    out[true, true, p...(p + h), p...(p + w)] = f64(x)
    out
  end

  # The window [N, C, OH, OW] at kernel offset (ky, kx) of a padded input.
  def window(xp, ky, kx, stride, oh, ow)
    xp[true, true, (ky...(ky + (stride * (oh - 1)) + 1)).step(stride), (kx...(kx + (stride * (ow - 1)) + 1)).step(stride)]
  end

  def out_size(size, k, stride, pad) = ((size + (2 * pad) - k) / stride) + 1

  # conv2d in f64 as a sum over kernel offsets.
  def conv_ref(x, w, stride, pad)
    n, _, h, wd = x.shape
    co, _, kh, kw = w.shape
    oh, ow = out_size(h, kh, stride, pad), out_size(wd, kw, stride, pad)
    xp, wf = padded(x, pad), f64(w)
    y = Numo::DFloat.zeros(n, oh, ow, co)
    kh.times do |ky|
      kw.times do |kx|
        patch = window(xp, ky, kx, stride, oh, ow).transpose(0, 2, 3, 1).reshape(n * oh * ow, x.shape[1])
        y += patch.dot(wf[true, true, ky, kx].transpose).reshape(n, oh, ow, co)
      end
    end
    y.transpose(0, 3, 1, 2)
  end

  # Max pooling in plain Ruby: padding counts as 0, ties go to the first.
  def maxpool_ref(x, kh, kw, stride, pad)
    n, ch, h, w = x.shape
    oh, ow = out_size(h, kh, stride, pad), out_size(w, kw, stride, pad)
    xf = f64(x)
    y = Numo::DFloat.zeros(n, ch, oh, ow)
    idx = Numo::Int32.zeros(n, ch, oh, ow)
    [n, ch, oh, ow].map { |d| (0...d).to_a }.reduce(:product).map(&:flatten).each do |i, j, oy, ox|
      best = nil
      kh.times do |ky|
        kw.times do |kx|
          iy, ix = (oy * stride) - pad + ky, (ox * stride) - pad + kx
          inside = iy.between?(0, h - 1) && ix.between?(0, w - 1)
          v = inside ? xf[i, j, iy, ix] : 0.0
          best = [v, inside ? (((i * ch) + j) * h * w) + (iy * w) + ix : -1] if best.nil? || v > best[0]
        end
      end
      y[i, j, oy, ox], idx[i, j, oy, ox] = best
    end
    [y, idx]
  end

  # Normalization in f64 over the rows of x reshaped to [rows, K], then
  # scaled per channel.
  def norm_ref(x, gamma, beta, eps, groups: nil)
    xf = f64(x)
    n, ch = x.shape
    xh =
      if groups
        rows = xf.reshape(n * groups, xf.size / (n * groups))
        mu = rows.mean(axis: 1, keepdims: true)
        var = ((rows - mu)**2).mean(axis: 1, keepdims: true)
        ((rows - mu) / Numo::NMath.sqrt(var + eps)).reshape(*x.shape)
      else
        axes = [0] + (2...x.ndim).to_a
        mu = xf.mean(axis: axes, keepdims: true)
        var = ((xf - mu)**2).mean(axis: axes, keepdims: true)
        (xf - mu) / Numo::NMath.sqrt(var + eps)
      end
    per_channel = [1, ch] + [1] * (x.ndim - 2)
    xh * f64(gamma).reshape(*per_channel) + (beta ? f64(beta).reshape(*per_channel) : 0.0)
  end

  %i[f32 f64].each do |dtype|
    with dtype.to_s do
      [[1, 0], [1, 1], [2, 1], [2, 0], [3, 2]].each do |stride, pad|
        it "convolves with stride #{stride} and padding #{pad}" do
          x, w = rand_array(dtype, 2, 3, 9, 8, seed: 1), rand_array(dtype, 4, 3, 3, 2, seed: 2)
          want = conv_ref(x, w, stride, pad)
          expect_close(c.conv2d(cpu(x), cpu(w), stride, pad), want, dtype)
          y, planes = c.conv2d_saving(cpu(x), cpu(w), stride, pad)
          expect_close(y, want, dtype)
          expect(planes.shape).to be == [3 * 3 * 2, 2 * want.shape[2] * want.shape[3]]
        end

        it "gives a weight gradient adjoint to the convolution (stride #{stride}, padding #{pad})" do
          x, w = rand_array(dtype, 2, 3, 9, 8, seed: 3), rand_array(dtype, 4, 3, 3, 2, seed: 4)
          y, planes = c.conv2d_saving(cpu(x), cpu(w), stride, pad)
          g = rand_array(dtype, *y.shape, seed: 5)
          dw = c.conv2d_weight_grad(cpu(x), cpu(g), [3, 2], stride, pad, nil)
          expect(dw.shape).to be == w.shape
          expect_adjoint(dot(y, g), dot(w, dw), dtype)
          expect(c.conv2d_weight_grad(cpu(x), cpu(g), [3, 2], stride, pad, planes) == dw).to be == true
        end

        it "transposes the convolution (stride #{stride}, padding #{pad})" do
          z, w = rand_array(dtype, 2, 4, 9, 8, seed: 6), rand_array(dtype, 3, 4, 3, 3, seed: 7)
          conv = c.conv2d(cpu(z), cpu(w), stride, pad)
          x = rand_array(dtype, *conv.shape, seed: 8)
          output_padding = [9, 8].zip(conv.shape[2..]).map { |size, o| size - (((o - 1) * stride) - (2 * pad) + 3) }
          t = c.conv_transpose2d(cpu(x), cpu(w), stride, pad, output_padding)
          expect(t.shape).to be == z.shape
          expect_adjoint(dot(conv, x), dot(z, t), dtype)
        end

        it "max-pools with stride #{stride} and padding #{pad}" do
          next if pad > 1

          x = rand_array(dtype, 2, 3, 7, 6, seed: 9)
          want_y, want_idx = maxpool_ref(x, 3, 2, stride, pad)
          y, argmax = c.maxpool2d(cpu(x), [3, 2], stride, pad)
          expect_close(y, want_y, dtype)
          expect(argmax.dtype).to be == :i32
          expect(argmax.to_numo).to be == want_idx
          g = rand_array(dtype, *y.shape, seed: 10)
          dx = c.maxpool2d_grad(cpu(g), argmax, x.shape)
          expect(dx.dtype).to be == dtype
          expect_adjoint(dot(y, g), dot(x, dx), dtype)
        end
      end

      # Convolutions work on tiles, as many images as fit in 1 MB or make
      # 256 output positions, and copy whole pieces of image rows: x's
      # shape, w's, stride, padding.
      {
        "tiles of one or two images" => [[5, 3, 40, 40], [4, 3, 5, 5], 1, 0],
        "a last tile smaller than the others" => [[400, 3, 9, 8], [4, 3, 3, 2], 1, 0],
        "many channels and small images" => [[20, 600, 4, 4], [2, 600, 3, 3], 1, 1],
        "rows of more than 64 values" => [[2, 1, 3, 71], [2, 1, 2, 3], 1, 1],
        "a 1x1 kernel" => [[3, 4, 5, 6], [2, 4, 1, 1], 1, 0],
        "windows all in the padding" => [[2, 2, 3, 4], [3, 2, 2, 2], 1, 3],
        "windows all in the padding, with a stride" => [[2, 2, 3, 4], [3, 2, 2, 2], 2, 4],
        "a stride longer than the kernel" => [[2, 2, 9, 11], [3, 2, 2, 1], 4, 1],
        "a kernel as large as the padded input" => [[2, 2, 3, 4], [3, 2, 5, 6], 1, 1]
      }.each do |name, (x_shape, w_shape, stride, pad)|
        it "convolves, and gives both gradients, with #{name}" do
          x, w = rand_array(dtype, *x_shape, seed: 21), rand_array(dtype, *w_shape, seed: 22)
          y, planes = c.conv2d_saving(cpu(x), cpu(w), stride, pad)
          expect_close(y, conv_ref(x, w, stride, pad), dtype)
          expect(c.conv2d(cpu(x), cpu(w), stride, pad) == y).to be == true

          g = rand_array(dtype, *y.shape, seed: 23)
          dw = c.conv2d_weight_grad(cpu(x), cpu(g), w_shape[2..], stride, pad, planes)
          expect_adjoint(dot(y, g), dot(w, dw), dtype)
          expect(c.conv2d_weight_grad(cpu(x), cpu(g), w_shape[2..], stride, pad, nil) == dw).to be == true

          output_padding = [2, 3].map { |i| x_shape[i] - (((y.shape[i] - 1) * stride) - (2 * pad) + w_shape[i]) }
          dx = c.conv_transpose2d(cpu(g), cpu(w), stride, pad, output_padding)
          expect(dx.shape).to be == x_shape
          expect_adjoint(dot(y, g), dot(x, dx), dtype)
        end
      end

      it "gives empty or zero results for empty operands" do
        none = c.zeros([0, 3, 5, 5], dtype)
        w = cpu(rand_array(dtype, 4, 3, 3, 3, seed: 24))
        y, planes = c.conv2d_saving(none, w, 1, 0)
        expect([y.shape, planes]).to be == [[0, 4, 3, 3], nil]
        expect(c.conv2d_weight_grad(none, y, [3, 3], 1, 0, nil) == c.zeros([4, 3, 3, 3], dtype)).to be == true
        expect(c.conv_transpose2d(y, w, 1, 0, [0, 0]).shape).to be == [0, 3, 5, 5]
      end

      it "takes views as inputs" do
        x, w = rand_array(dtype, 2, 3, 6, 6, seed: 11), rand_array(dtype, 4, 3, 3, 3, seed: 12)
        view = c.transpose(c.contiguous(c.transpose(cpu(x), [0, 1, 3, 2])), [0, 1, 3, 2])
        expect(view.contiguous?).to be == false
        expect(c.conv2d(view, cpu(w), 1, 1) == c.conv2d(cpu(x), cpu(w), 1, 1)).to be == true
        expect(c.maxpool2d(view, [2, 2], 2, 0)[0] == c.maxpool2d(cpu(x), [2, 2], 2, 0)[0]).to be == true
        expect(c.batchnorm2d(view, cpu(rand_array(dtype, 3, seed: 1)), nil, 1e-5)[0].to_numo).to be ==
          c.batchnorm2d(cpu(x), cpu(rand_array(dtype, 3, seed: 1)), nil, 1e-5)[0].to_numo
      end

      it "pads max pooling with zeros, recording padding cells as -1" do
        x = CPUNNCheck::NUMO.fetch(dtype).new(1, 1, 2, 2).fill(-1.0)
        y, argmax = c.maxpool2d(cpu(x), [2, 2], 2, 1)
        expect(y.to_numo).to be == CPUNNCheck::NUMO.fetch(dtype).zeros(1, 1, 2, 2)
        expect(argmax.to_numo.to_a.flatten.uniq).to be == [-1]
        expect(c.maxpool2d_grad(cpu(y.to_numo + 1), argmax, [1, 1, 2, 2]).to_numo.to_a.flatten).to be == [0, 0, 0, 0]
      end

      it "sends a tie's gradient to the first maximum only" do
        x = CPUNNCheck::NUMO.fetch(dtype)[[[[1, 1], [1, 1]]]]
        y, argmax = c.maxpool2d(cpu(x), [2, 2], 2, 0)
        expect(argmax.to_a).to be == [[[[0]]]]
        expect(c.maxpool2d_grad(cpu(y.to_numo * 3), argmax, [1, 1, 2, 2]).to_a).to be == [[[[3, 0], [0, 0]]]]
      end

      it "gives the channels' means and unbiased variances, alone and with batch normalization" do
        [[3, 4, 5, 2], [1, 2, 1, 1], [2, 3, 7]].each do |shape|
          x = (rand_array(dtype, *shape, seed: 13) * 3) + 1
          mean, var = c.batchnorm2d_statistics(cpu(x))
          channels = cpu(x.transpose(1, 0, *(2...shape.size))).to_a.map(&:flatten)
          means = channels.map { |v| v.sum / v.size.to_f }
          want = [means, channels.zip(means).map { |v, m| v.sum { |e| (e - m)**2 } / [v.size - 1, 1].max }]
          [mean, var].zip(want) do |got, list|
            expect([got.dtype, got.shape]).to be == [dtype, [shape[1]]]
            expect_close(got, CPUNNCheck::NUMO.fetch(dtype).cast(list), dtype)
          end
          with = c.batchnorm2d(cpu(x), cpu(rand_array(dtype, shape[1], seed: 1)), nil, 1e-5).last(2)
          expect(with.map(&:to_binary)).to be == [mean, var].map(&:to_binary)
        end
        mean, var = c.batchnorm2d_statistics(c.zeros([0, 2, 3, 3], dtype))
        expect([mean.to_a.map(&:nan?), var.to_a]).to be == [[true, true], [0.0, 0.0]]
      end

      [nil, 2].each do |groups|
        name = groups ? "group" : "batch"
        cpu_mod = Maurograd::CPU
        norm = ->(x, gamma, beta) { groups ? cpu_mod.group_norm(x, gamma, beta, groups, 1e-5) : cpu_mod.batchnorm2d(x, gamma, beta, 1e-5) }
        norm_grad = ->(g, xh, inv, gamma) { groups ? cpu_mod.group_norm_grad(g, xh, inv, gamma, groups) : cpu_mod.batchnorm2d_grad(g, xh, inv, gamma) }

        it "normalizes by #{name}, with and without a shift" do
          x = rand_array(dtype, 3, 4, 5, 2, seed: 13) * 3 + 1
          gamma, beta = rand_array(dtype, 4, seed: 14), rand_array(dtype, 4, seed: 15)
          y, x_hat, inv = norm.call(cpu(x), cpu(gamma), cpu(beta))
          expect_close(y, norm_ref(x, gamma, beta, 1e-5, groups: groups), dtype)
          expect_close(x_hat, norm_ref(x, CPUNNCheck::NUMO.fetch(dtype).ones(4), nil, 1e-5, groups: groups), dtype)
          expect(inv.shape).to be == [groups ? 3 * groups : 4]
          expect_close(norm.call(cpu(x), cpu(gamma), nil)[0], norm_ref(x, gamma, nil, 1e-5, groups: groups), dtype)
        end

        it "normalizes 3D and 5D inputs by #{name}" do
          [[2, 4, 7], [2, 4, 2, 3, 2]].each do |shape|
            x, gamma = rand_array(dtype, *shape, seed: 16), rand_array(dtype, 4, seed: 17)
            expect_close(norm.call(cpu(x), cpu(gamma), nil)[0], norm_ref(x, gamma, nil, 1e-5, groups: groups), dtype)
          end
        end

        if dtype == :f64
          it "gives the #{name} normalization's gradients (finite differences)" do
            x, gamma, beta = rand_array(:f64, 3, 4, 3, 2, seed: 18), rand_array(:f64, 4, seed: 19), rand_array(:f64, 4, seed: 20)
            r = rand_array(:f64, 3, 4, 3, 2, seed: 21)
            loss = ->(xx, gg, bb) { (norm.call(cpu(xx), cpu(gg), cpu(bb))[0].to_numo * r).sum }
            _, x_hat, inv = norm.call(cpu(x), cpu(gamma), cpu(beta))
            dx, dgamma, dbeta = norm_grad.call(cpu(r), x_hat, inv, cpu(gamma))
            h = 1e-6
            numeric = lambda do |which, arr, i|
              plus, minus = arr.dup, arr.dup
              plus[i] += h
              minus[i] -= h
              args = ->(v) { [x, gamma, beta].each_with_index.map { |a, k| (k == which) ? v : a } }
              (loss.call(*args.call(plus)) - loss.call(*args.call(minus))) / (2 * h)
            end
            [0, 7, 13, 30, 71].each { |i| expect((numeric.call(0, x, i) - dx.to_numo[i]).abs).to be < 1e-7 }
            4.times do |i|
              expect((numeric.call(1, gamma, i) - dgamma.to_numo[i]).abs).to be < 1e-7
              expect((numeric.call(2, beta, i) - dbeta.to_numo[i]).abs).to be < 1e-7
            end
          end
        end
      end
    end
  end

  with "argument checks" do
    let(:x) { cpu(Numo::SFloat.new(1, 2, 5, 5).rand) }
    let(:w) { cpu(Numo::SFloat.new(3, 2, 3, 3).rand) }

    it "refuses mixed and integer dtypes" do
      expect { c.conv2d(x, c.cast(w, :f64), 1, 0) }.to raise_exception(ArgumentError, message: be =~ /dtypes differ/)
      expect { c.conv2d(c.cast(x, :i32), c.cast(w, :i32), 1, 0) }.to raise_exception(ArgumentError, message: be =~ /f32 or f64/)
      expect { c.maxpool2d(c.cast(x, :i32), [2, 2], 1, 0) }.to raise_exception(ArgumentError)
    end

    it "refuses bad shapes and windows" do
      expect { c.conv2d(c.reshape(x, [2, 5, 5]), w, 1, 0) }.to raise_exception(ArgumentError, message: be =~ /dimensions/)
      expect { c.conv2d(x, cpu(Numo::SFloat.new(3, 1, 3, 3).rand), 1, 0) }.to raise_exception(ArgumentError, message: be =~ /channels/)
      expect { c.conv2d(x, w, 0, 0) }.to raise_exception(ArgumentError, message: be =~ /stride/)
      expect { c.conv2d(x, w, 1, -1) }.to raise_exception(ArgumentError, message: be =~ /padding/)
      expect { c.conv2d(x, cpu(Numo::SFloat.new(3, 2, 7, 7).rand), 1, 0) }.to raise_exception(ArgumentError, message: be =~ /larger/)
      expect { c.maxpool2d(x, [2], 1, 0) }.to raise_exception(ArgumentError)
      expect { c.conv_transpose2d(x, cpu(Numo::SFloat.new(2, 3, 3, 3).rand), 2, 0, [2, 0]) }.to raise_exception(ArgumentError, message: be =~ /output_padding/)
    end

    it "keeps no more than 32 MB for the weight gradient" do
      w = cpu(rand_array(:f32, 2, 16, 3, 3, seed: 25))
      kept, dropped = [56, 57].map { |n| c.conv2d_saving(c.zeros([n, 16, 32, 32], :f32), w, 1, 1).last }
      expect(kept.shape).to be == [144, 56 * 32 * 32]
      expect(dropped).to be_nil
    end

    it "refuses saved planes or an argmax that don't fit" do
      g = c.conv2d(x, w, 1, 0)
      expect { c.conv2d_weight_grad(x, g, [3, 3], 1, 0, c.zeros([17, 9], :f32)) }.to raise_exception(ArgumentError, message: be =~ /planes/)
      expect { c.conv2d_weight_grad(x, g, [2, 2], 1, 0, nil) }.to raise_exception(ArgumentError, message: be =~ /g's shape/)
      y, argmax = c.maxpool2d(x, [2, 2], 2, 0)
      expect { c.maxpool2d_grad(y, c.cast(argmax, :f32), [1, 2, 5, 5]) }.to raise_exception(ArgumentError, message: be =~ /i32/)
      expect { c.maxpool2d_grad(y, argmax, [1, 2, 2, 2]) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
    end

    it "refuses bad normalization parameters" do
      gamma = cpu(Numo::SFloat.ones(2))
      expect { c.batchnorm2d(x, cpu(Numo::SFloat.ones(3)), nil, 1e-5) }.to raise_exception(ArgumentError, message: be =~ /gamma must have 2/)
      expect { c.group_norm(x, gamma, nil, 3, 1e-5) }.to raise_exception(ArgumentError, message: be =~ /multiple/)
      _, x_hat, inv = c.group_norm(x, gamma, nil, 2, 1e-5)
      expect { c.group_norm_grad(x, x_hat, inv, gamma, 1) }.to raise_exception(ArgumentError, message: be =~ /inv_std/)
      expect { c.batchnorm2d_grad(c.reshape(x, [1, 2, 25]), x_hat, inv, gamma) }.to raise_exception(ArgumentError, message: be =~ /differ in shape/)
    end
  end
end
