module Maurograd
  module Backends
    module Ruby
      # The Ruby backend's IR kernels (see CPU::Kernels for the contract),
      # in plain Ruby loops over the arrays' flat values. Operands of
      # different dtypes raise ArgumentError, as on the CPU backend; i32
      # arithmetic wraps around at 32 bits, as C's does.
      module Kernels
        # The smallest i32 value.
        I32_MIN = -(2**31)

        # The largest i32 value.
        I32_MAX = (2**31) - 1

        # The number of i32 values.
        I32_RANGE = 2**32

        module_function

        # Whether Ruby has Math.log1p (Ruby 4.0 does, 3.3 and 3.4 don't).
        LOG1P = Math.respond_to?(:log1p)

        # --- Unary --------------------------------------------------------------

        # (see CPU::Kernels.neg)
        def neg(x) = unary(x) { |v| -v }

        # (see CPU::Kernels.abs)
        def abs(x) = unary(x, &:abs)

        # (see CPU::Kernels.exp)
        def exp(x) = float_unary(:exp, x) { |v| Math.exp(v) }

        # (see CPU::Kernels.log): NaN for negative values.
        def log(x) = float_unary(:log, x) { |v| (v < 0) ? Float::NAN : Math.log(v) }

        # (see CPU::Kernels.log1p): NaN below -1.
        def log1p(x) = float_unary(:log1p, x) { |v| (v < -1) ? Float::NAN : log1p_value(v) }

        # (see CPU::Kernels.sin)
        def sin(x) = float_unary(:sin, x) { |v| Math.sin(v) }

        # (see CPU::Kernels.cos)
        def cos(x) = float_unary(:cos, x) { |v| Math.cos(v) }

        # (see CPU::Kernels.sqrt): NaN for negative values; -0 for -0
        # (Ruby's Math.sqrt would give +0).
        def sqrt(x) = float_unary(:sqrt, x) { |v| sqrt_value(v) }

        # (see CPU::Kernels.tanh)
        def tanh(x) = float_unary(:tanh, x) { |v| Math.tanh(v) }

        # (see CPU::Kernels.logistic)
        def logistic(x) = float_unary(:logistic, x) { |v| 1.0 / (1.0 + Math.exp(-v)) }

        # (see CPU::Kernels.pow): NaN for a negative base and a fractional
        # exponent (where Ruby would give a Complex). The exponent is
        # raised as a Float, through C's pow as the CPU kernel does:
        # TruffleRuby computes Float ** Integer differently once compiled
        # than interpreted, in the last bit.
        def pow(x, exponent)
          exponent = exponent.to_f
          float_unary(:pow, x) do |v|
            r = v**exponent
            r.is_a?(Float) ? r : Float::NAN
          end
        end

        # --- Binary (broadcasting) ----------------------------------------------

        # (see CPU::Kernels.add)
        def add(a, b) = binary(:add, a, b, wrap: true) { |u, v| u + v }

        # (see CPU::Kernels.sub)
        def sub(a, b) = binary(:sub, a, b, wrap: true) { |u, v| u - v }

        # (see CPU::Kernels.mul)
        def mul(a, b) = binary(:mul, a, b, wrap: true) { |u, v| u * v }

        # (see CPU::Kernels.div)
        def div(a, b)
          float!(:div, a)
          binary(:div, a, b) { |u, v| u / v }
        end

        # (see CPU::Kernels.maximum)
        def maximum(a, b)
          if a.dtype == :i32
            binary(:maximum, a, b) { |u, v| (u > v) ? u : v }
          else
            binary(:maximum, a, b) do |u, v|
              if u.nan? || v.nan? then Float::NAN
              elsif u > v then u
              else
                v
              end
            end
          end
        end

        # (see CPU::Kernels.minimum)
        def minimum(a, b)
          if a.dtype == :i32
            binary(:minimum, a, b) { |u, v| (u < v) ? u : v }
          else
            binary(:minimum, a, b) do |u, v|
              if u.nan? || v.nan? then Float::NAN
              elsif u < v then u
              else
                v
              end
            end
          end
        end

        # (see CPU::Kernels.greater)
        def greater(a, b)
          one, zero = units(a.dtype)
          binary(:greater, a, b) { |u, v| (u > v) ? one : zero }
        end

        # (see CPU::Kernels.greater_equal)
        def greater_equal(a, b)
          one, zero = units(a.dtype)
          binary(:greater_equal, a, b) { |u, v| (u >= v) ? one : zero }
        end

        # --- Reductions ---------------------------------------------------------

        # (see CPU::Kernels.reduce_sum): floats with Ruby's compensated
        # Array#sum.
        def reduce_sum(x, axes, keepdims)
          reduce(x, axes, keepdims) do |chunk|
            (x.dtype == :i32) ? wrap32(chunk.sum) : chunk.sum(0.0)
          end
        end

        # (see CPU::Kernels.reduce_max): NaN if any value is; -Infinity (the
        # smallest i32) over no values.
        def reduce_max(x, axes, keepdims)
          if x.dtype == :i32
            reduce(x, axes, keepdims) { |chunk| chunk.max || I32_MIN }
          else
            reduce(x, axes, keepdims) do |chunk|
              if chunk.any?(&:nan?)
                Float::NAN
              else
                chunk.reduce(-Float::INFINITY) { |best, v| (v > best) ? v : best }
              end
            end
          end
        end

        # --- Shape ----------------------------------------------------------------

        # (see CPU::Kernels.reshape)
        def reshape(x, shape)
          size = shape.reduce(1, :*)
          raise ArgumentError, "reshape: #{x.size} elements can't take shape #{shape.inspect}" unless size == x.size

          Array.new(x.values, shape, x.dtype)
        end

        # (see CPU::Kernels.transpose)
        def transpose(x, perm)
          unless perm.sort == (0...x.ndim).to_a
            raise ArgumentError, "transpose: #{perm.inspect} is not a permutation of the #{x.ndim} axes"
          end

          return x if perm.each_with_index.all? { |a, i| a == i }

          strides = contiguous_strides(x.shape)
          shape = perm.map { |a| x.shape[a] }
          Array.new(gather(x.values, 0, perm.map { |a| strides[a] }, shape), shape, x.dtype)
        end

        # (see CPU::Kernels.broadcast_to)
        def broadcast_to(x, shape)
          return x if x.shape == shape
          raise ArgumentError, "can't broadcast #{x.shape.inspect} to #{shape.inspect}" unless broadcast_shape(x.shape, shape) == shape

          Array.new(gather(x.values, 0, broadcast_strides(x.shape, shape), shape), shape, x.dtype)
        end

        # (see CPU::Kernels.slice)
        def slice(x, axis, start, stop)
          unless axis.between?(0, x.ndim - 1) && start.between?(0, stop) && stop <= x.shape[axis]
            raise ArgumentError, "slice: #{start}...#{stop} along axis #{axis} of #{x.shape.inspect}"
          end

          strides = contiguous_strides(x.shape)
          shape = x.shape.dup
          shape[axis] = stop - start
          Array.new(gather(x.values, start * strides[axis], strides, shape), shape, x.dtype)
        end

        # (see CPU::Kernels.pad)
        def pad(x, axis, before, after)
          raise ArgumentError, "pad: needs before, after >= 0, got #{before}, #{after}" if before.negative? || after.negative?

          zero = units(x.dtype).last
          outer = x.shape[0...axis].reduce(1, :*)
          inner = x.shape[(axis + 1)..].reduce(1, :*)
          row = x.shape[axis] * inner
          head = ::Array.new(before * inner, zero)
          tail = ::Array.new(after * inner, zero)
          values = []
          outer.times { |o| values.concat(head, x.values[o * row, row], tail) }
          shape = x.shape.dup
          shape[axis] += before + after
          Array.new(values, shape, x.dtype)
        end

        # (see CPU::Kernels.concat)
        def concat(xs, axis)
          first = xs.first
          xs.each do |x|
            raise ArgumentError, "concat: dtypes differ: #{first.dtype}, #{x.dtype}" unless x.dtype == first.dtype
            next if x.ndim == first.ndim && x.shape.each_index.all? { |i| i == axis || x.shape[i] == first.shape[i] }

            raise ArgumentError, "concat: can't join #{xs.map(&:shape).inspect} along axis #{axis}"
          end
          outer = first.shape[0...axis].reduce(1, :*)
          inner = first.shape[(axis + 1)..].reduce(1, :*)
          values = []
          outer.times do |o|
            xs.each do |x|
              row = x.shape[axis] * inner
              values.concat(x.values[o * row, row])
            end
          end
          shape = first.shape.dup
          shape[axis] = xs.sum { |x| x.shape[axis] }
          Array.new(values, shape, first.dtype)
        end

        # --- Linear algebra -----------------------------------------------------

        # (see CPU::Kernels.matmul): the naive triple loop.
        def matmul(a, b, transpose_a, transpose_b)
          float!(:matmul, a)
          same_dtype!(:matmul, a, b)
          a = transpose(a, [1, 0]) if transpose_a
          b = transpose(b, [1, 0]) if transpose_b
          m, k = a.shape
          k_b, n = b.shape
          raise ArgumentError, "matmul: shapes #{a.shape.inspect} and #{b.shape.inspect} don't match" unless a.ndim == 2 && b.ndim == 2 && k == k_b

          av = a.values
          bv = b.values
          c = ::Array.new(m * n, 0.0)
          i = 0
          while i < m
            row = i * n
            p = 0
            while p < k
              aip = av[(i * k) + p]
              brow = p * n
              j = 0
              while j < n
                c[row + j] += aip * bv[brow + j]
                j += 1
              end
              p += 1
            end
            i += 1
          end
          Array.new(c, [m, n], a.dtype)
        end

        # (see CPU::Kernels.solve): Gaussian elimination with partial
        # pivoting.
        def solve(a, b)
          float!(:solve, a)
          same_dtype!(:solve, a, b)
          n = square!(:solve, a)
          raise ArgumentError, "solve: needs b of shape [#{n}] or [#{n}, k], got #{b.shape.inspect}" unless [1, 2].include?(b.ndim) && b.shape[0] == n

          lu, perm, singular = lu_decompose(a)
          raise ArgumentError, "solve: singular matrix" if singular

          Array.new(lu_solve(lu, perm, n, b.values, (b.ndim == 1) ? 1 : b.shape[1]), b.shape, a.dtype)
        end

        # (see CPU::Kernels.inv)
        def inv(a)
          float!(:inv, a)
          n = square!(:inv, a)
          lu, perm, singular = lu_decompose(a)
          raise ArgumentError, "inv: singular matrix" if singular

          identity = ::Array.new(n * n, 0.0)
          n.times { |i| identity[(i * n) + i] = 1.0 }
          Array.new(lu_solve(lu, perm, n, identity, n), [n, n], a.dtype)
        end

        # (see CPU::Kernels.logdet)
        def logdet(a)
          float!(:logdet, a)
          n = square!(:logdet, a)
          lu, _perm, singular = lu_decompose(a)
          value = singular ? -Float::INFINITY : (0...n).sum(0.0) { |i| Math.log(lu[(i * n) + i].abs) }
          Array.new([value], [], a.dtype)
        end

        # --- Convolution and pooling --------------------------------------------

        # (see CPU::Kernels.conv2d): direct loops over the windows.
        def conv2d(x, w, stride, padding)
          float!(:conv2d, x)
          same_dtype!(:conv2d, x, w)
          n, c, h, wd = x.shape
          co, _c, kh, kw = w.shape
          oh, ow = window_output(h, wd, kh, kw, stride, padding)
          xv = x.values
          wv = w.values
          y = ::Array.new(n * co * oh * ow, 0.0)
          o = 0
          n.times do |b|
            co.times do |f|
              oh.times do |oy|
                ow.times do |ox|
                  s = 0.0
                  c.times do |ch|
                    xbase = ((b * c) + ch) * h
                    wbase = ((f * c) + ch) * kh
                    kh.times do |ky|
                      iy = (oy * stride) - padding + ky
                      next unless iy >= 0 && iy < h

                      xrow = (xbase + iy) * wd
                      wrow = (wbase + ky) * kw
                      kw.times do |kx|
                        ix = (ox * stride) - padding + kx
                        s += xv[xrow + ix] * wv[wrow + kx] if ix >= 0 && ix < wd
                      end
                    end
                  end
                  y[o] = s
                  o += 1
                end
              end
            end
          end
          Array.new(y, [n, co, oh, ow], x.dtype)
        end

        # (see CPU::Kernels.conv_transpose2d): every input element's
        # contribution scattered into the output.
        def conv_transpose2d(x, w, stride, padding, output_padding)
          float!(:conv_transpose2d, x)
          same_dtype!(:conv_transpose2d, x, w)
          n, ci, h, wd = x.shape
          _ci, co, kh, kw = w.shape
          pad_h, pad_w = output_padding
          oh = ((h - 1) * stride) - (2 * padding) + kh + pad_h
          ow = ((wd - 1) * stride) - (2 * padding) + kw + pad_w
          xv = x.values
          wv = w.values
          y = ::Array.new(n * co * oh * ow, 0.0)
          n.times do |b|
            ci.times do |ch|
              h.times do |iy|
                wd.times do |ix|
                  v = xv[(((((b * ci) + ch) * h) + iy) * wd) + ix]
                  co.times do |f|
                    ybase = ((b * co) + f) * oh
                    wbase = ((ch * co) + f) * kh
                    kh.times do |ky|
                      oy = (iy * stride) - padding + ky
                      next unless oy >= 0 && oy < oh

                      kw.times do |kx|
                        ox = (ix * stride) - padding + kx
                        y[((ybase + oy) * ow) + ox] += v * wv[((wbase + ky) * kw) + kx] if ox >= 0 && ox < ow
                      end
                    end
                  end
                end
              end
            end
          end
          Array.new(y, [n, co, oh, ow], x.dtype)
        end

        # (see CPU::Kernels.conv2d_weight_grad)
        def conv2d_weight_grad(x, g, kernel, stride, padding)
          float!(:conv2d_weight_grad, x)
          same_dtype!(:conv2d_weight_grad, x, g)
          n, c, h, wd = x.shape
          _n, co, oh, ow = g.shape
          kh, kw = kernel
          xv = x.values
          gv = g.values
          dw = ::Array.new(co * c * kh * kw, 0.0)
          o = 0
          co.times do |f|
            c.times do |ch|
              kh.times do |ky|
                kw.times do |kx|
                  s = 0.0
                  n.times do |b|
                    xbase = ((b * c) + ch) * h
                    gbase = ((b * co) + f) * oh
                    oh.times do |oy|
                      iy = (oy * stride) - padding + ky
                      next unless iy >= 0 && iy < h

                      ow.times do |ox|
                        ix = (ox * stride) - padding + kx
                        s += gv[((gbase + oy) * ow) + ox] * xv[((xbase + iy) * wd) + ix] if ix >= 0 && ix < wd
                      end
                    end
                  end
                  dw[o] = s
                  o += 1
                end
              end
            end
          end
          Array.new(dw, [co, c, kh, kw], x.dtype)
        end

        # (see CPU::Kernels.maxpool2d)
        def maxpool2d(x, kernel, stride, padding)
          float!(:maxpool2d, x)
          y, _argmax, shape = pool(x, kernel, stride, padding)
          Array.new(y, shape, x.dtype)
        end

        # (see CPU::Kernels.maxpool2d_grad): each window's gradient goes to
        # its first maximum, and nowhere when that is a padding cell.
        def maxpool2d_grad(g, x, kernel, stride, padding)
          float!(:maxpool2d_grad, x)
          same_dtype!(:maxpool2d_grad, g, x)
          _y, argmax, = pool(x, kernel, stride, padding)
          dx = ::Array.new(x.size, 0.0)
          gv = g.values
          argmax.each_with_index { |i, o| dx[i] += gv[o] if i >= 0 }
          Array.new(dx, x.shape, x.dtype)
        end

        # --- Creation -----------------------------------------------------------

        # (see CPU::Kernels.constant)
        def constant(value, dtype) = Ruby.scalar(value, dtype)

        # (see CPU::Kernels.one_hot)
        def one_hot(indices, num_classes, dtype)
          raise ArgumentError, "one_hot: needs i32 indices, got #{indices.dtype}" unless indices.dtype == :i32

          one, zero = units(dtype)
          values = ::Array.new(indices.size * num_classes, zero)
          indices.values.each_with_index do |k, i|
            raise ArgumentError, "one_hot: index #{k} out of range for #{num_classes} classes" unless k.between?(0, num_classes - 1)

            values[(i * num_classes) + k] = one
          end
          Array.new(values, [*indices.shape, num_classes], dtype)
        end

        # (see CPU::Kernels.cast): floats to i32 truncate toward zero, and
        # NaN, infinities and values out of the i32 range give the smallest
        # i32, as on the CPU backend.
        def cast(x, dtype)
          return x if x.dtype == dtype

          values = if dtype == :i32
            x.values.map { |v| (v.finite? && v > I32_MIN - 1 && v < I32_MAX + 1) ? v.to_i : I32_MIN }
          elsif x.dtype == :i32
            Ruby.input(x.values.map(&:to_f), dtype)
          else
            # f64 to f32 rounds; f32 to f64 takes the float32 values.
            Ruby.input(x.values, :f32)
          end
          Array.new(values, x.shape, dtype)
        end

        # --- Random (the CPU backend's generator, Philox in Ruby) ---------------

        # (see CPU::Kernels.random_normal)
        def random_normal(shape, dtype) = Ruby.generator.draw(:normal, shape, dtype, sampler: Philox)

        # (see CPU::Kernels.random_uniform)
        def random_uniform(shape, dtype) = Ruby.generator.draw(:uniform, shape, dtype, sampler: Philox)

        # (see CPU::Kernels.random_bernoulli)
        def random_bernoulli(shape, p, dtype) = Ruby.generator.draw(:bernoulli, shape, dtype, p, sampler: Philox)

        # --- Extension ops ------------------------------------------------------

        # (see CPU::Kernels.relu): 0 for NaN, +0 for -0.
        def relu(x)
          float!(:relu, x)
          unary(x) { |v| (v > 0) ? v : 0.0 }
        end

        # (see CPU::Kernels.relu_grad)
        def relu_grad(g, x)
          float!(:relu_grad, g)
          binary(:relu_grad, g, x) { |u, v| (v > 0) ? u : 0.0 }
        end

        # (see CPU::Kernels.tanh_grad)
        def tanh_grad(g, y)
          float!(:tanh_grad, g)
          binary(:tanh_grad, g, y) { |u, v| u * (1.0 - (v * v)) }
        end

        # (see CPU::Kernels.logistic_grad)
        def logistic_grad(g, y)
          float!(:logistic_grad, g)
          binary(:logistic_grad, g, y) { |u, v| u * (v * (1.0 - v)) }
        end

        # --- Helpers ------------------------------------------------------------

        # The values of x mapped by the block, in x's dtype.
        #
        # @private
        def unary(x, &block)
          values = x.values.map(&block)
          values.map! { |v| wrap32(v) } if x.dtype == :i32
          Array.new(values, x.shape, x.dtype)
        end

        # A float-only unary kernel.
        #
        # @private
        def float_unary(name, x, &block)
          float!(name, x)
          Array.new(x.values.map(&block), x.shape, x.dtype)
        end

        # A broadcasting binary kernel: the block maps pairs of values.
        # wrap: wrap i32 results around at 32 bits.
        #
        # @private
        def binary(name, a, b, wrap: false)
          same_dtype!(name, a, b)
          shape = broadcast_shape(a.shape, b.shape)
          raise ArgumentError, "shapes #{a.shape.inspect} and #{b.shape.inspect} don't broadcast" unless shape

          values = if b.size == 1 && a.shape == shape
            v = b.values[0]
            a.values.map { |u| yield(u, v) }
          elsif a.size == 1 && b.shape == shape
            u = a.values[0]
            b.values.map { |v| yield(u, v) }
          else
            av = (a.shape == shape) ? a.values : broadcast_to(a, shape).values
            bv = (b.shape == shape) ? b.values : broadcast_to(b, shape).values
            n = av.size
            out = ::Array.new(n)
            i = 0
            while i < n
              out[i] = yield(av[i], bv[i])
              i += 1
            end
            out
          end
          values.map! { |v| wrap32(v) } if wrap && a.dtype == :i32
          Array.new(values, shape, a.dtype)
        end

        # The reduction of x over axes: the block reduces each output
        # element's values, gathered into one Ruby Array.
        #
        # @private
        def reduce(x, axes, keepdims, &block)
          return x if axes.empty?

          kept = (0...x.ndim).reject { |a| axes.include?(a) }
          moved = transpose(x, kept + axes)
          inner = axes.reduce(1) { |n, a| n * x.shape[a] }
          outer = kept.reduce(1) { |n, a| n * x.shape[a] }
          values = ::Array.new(outer) { |o| block.call(moved.values[o * inner, inner]) }
          shape = if keepdims
            x.shape.each_with_index.map { |d, a| axes.include?(a) ? 1 : d }
          else
            kept.map { |a| x.shape[a] }
          end
          Array.new(values, shape, x.dtype)
        end

        # The values of a strided view of src (offset and strides in
        # elements), row-major.
        #
        # @private
        def gather(src, offset, strides, shape)
          n = shape.reduce(1, :*)
          return [] if n.zero?
          return [src[offset]] if shape.empty?

          out = ::Array.new(n)
          nd = shape.size
          inner = shape[-1]
          step = strides[-1]
          index = ::Array.new(nd, 0)
          base = offset
          o = 0
          while o < n
            pos = base
            j = 0
            while j < inner
              out[o] = src[pos]
              o += 1
              pos += step
              j += 1
            end
            d = nd - 2
            while d >= 0
              index[d] += 1
              base += strides[d]
              break if index[d] < shape[d]

              base -= strides[d] * shape[d]
              index[d] = 0
              d -= 1
            end
          end
          out
        end

        # Row-major strides, in elements.
        #
        # @private
        def contiguous_strides(shape)
          stride = 1
          shape.reverse.map { |d| stride.tap { stride *= d } }.reverse
        end

        # The strides that read an array of `shape` as `target` (broadcast):
        # 0 along stretched and added axes.
        #
        # @private
        def broadcast_strides(shape, target)
          strides = contiguous_strides(shape)
          lead = target.size - shape.size
          target.each_index.map do |i|
            j = i - lead
            (j.negative? || shape[j] == 1) ? 0 : strides[j]
          end
        end

        # NumPy's broadcast shape of two shapes, or nil.
        #
        # @private
        def broadcast_shape(a, b)
          rank = [a.size, b.size].max
          a = [1] * (rank - a.size) + a
          b = [1] * (rank - b.size) + b
          a.zip(b).map do |p, q|
            return nil unless p == q || p == 1 || q == 1

            (p == 1) ? q : p
          end
        end

        # Max pooling: [values, argmax (flat input indices, -1 for a padding
        # cell), shape], with the CPU kernel's rules: padding cells count as
        # 0, and a value replaces the window's maximum only if larger (so
        # the first maximum wins, and NaN only if first).
        #
        # @private
        def pool(x, kernel, stride, padding)
          n, c, h, wd = x.shape
          kh, kw = kernel
          oh, ow = window_output(h, wd, kh, kw, stride, padding)
          xv = x.values
          y = ::Array.new(n * c * oh * ow)
          argmax = ::Array.new(y.size)
          o = 0
          (n * c).times do |plane|
            base = plane * h * wd
            oh.times do |oy|
              ow.times do |ox|
                best = nil
                best_i = -1
                kh.times do |ky|
                  iy = (oy * stride) - padding + ky
                  kw.times do |kx|
                    ix = (ox * stride) - padding + kx
                    inside = iy >= 0 && iy < h && ix >= 0 && ix < wd
                    v = inside ? xv[base + (iy * wd) + ix] : 0.0
                    next unless best.nil? || v > best

                    best = v
                    best_i = inside ? base + (iy * wd) + ix : -1
                  end
                end
                y[o] = best
                argmax[o] = best_i
                o += 1
              end
            end
          end
          [y, argmax, [n, c, oh, ow]]
        end

        # [OH, OW] of a sliding window, (H + 2 padding - KH) / stride + 1.
        #
        # @private
        def window_output(h, w, kh, kw, stride, padding)
          oh = ((h + (2 * padding) - kh) / stride) + 1
          ow = ((w + (2 * padding) - kw) / stride) + 1
          raise ArgumentError, "a #{kh}x#{kw} window does not fit #{h}x#{w} with padding #{padding}" unless oh.positive? && ow.positive?

          [oh, ow]
        end

        # LU decomposition with partial pivoting (the largest magnitude in
        # the column, the first on ties, as LAPACK's getrf): [LU values,
        # row permutation, singular?] with singular? true for a zero pivot.
        #
        # @private
        def lu_decompose(a)
          n = a.shape[0]
          lu = a.values.dup
          perm = (0...n).to_a
          singular = false
          n.times do |k|
            pivot = k
            best = lu[(k * n) + k].abs
            ((k + 1)...n).each do |i|
              v = lu[(i * n) + k].abs
              if v > best
                best = v
                pivot = i
              end
            end
            if best.zero?
              singular = true
              next
            end
            if pivot != k
              n.times { |j| lu[(k * n) + j], lu[(pivot * n) + j] = lu[(pivot * n) + j], lu[(k * n) + j] }
              perm[k], perm[pivot] = perm[pivot], perm[k]
            end
            d = lu[(k * n) + k]
            ((k + 1)...n).each do |i|
              f = (lu[(i * n) + k] /= d)
              ((k + 1)...n).each { |j| lu[(i * n) + j] -= f * lu[(k * n) + j] }
            end
          end
          [lu, perm, singular]
        end

        # x with LU x = P b, for b [n, cols] (row-major values).
        #
        # @private
        def lu_solve(lu, perm, n, b, cols)
          x = ::Array.new(n * cols)
          n.times { |i| cols.times { |j| x[(i * cols) + j] = b[(perm[i] * cols) + j].to_f } }
          cols.times do |j|
            n.times do |i|
              s = x[(i * cols) + j]
              i.times { |p| s -= lu[(i * n) + p] * x[(p * cols) + j] }
              x[(i * cols) + j] = s
            end
            (n - 1).downto(0) do |i|
              s = x[(i * cols) + j]
              ((i + 1)...n).each { |p| s -= lu[(i * n) + p] * x[(p * cols) + j] }
              x[(i * cols) + j] = s / lu[(i * n) + i]
            end
          end
          x
        end

        # The square root of a value: NaN for negative values, and -0 for
        # -0 (Ruby's Math.sqrt would give +0).
        #
        # @private
        def sqrt_value(v)
          return Float::NAN if v < 0

          v.zero? ? v : Math.sqrt(v)
        end

        # log(1 + v), through Math.log1p where Ruby has it (Ruby 4.0), else
        # log1p_fallback.
        #
        # @private
        def log1p_value(v) = LOG1P ? Math.log1p(v) : log1p_fallback(v)

        # log(1 + v), for v >= -1, for Rubies without Math.log1p (before
        # 4.0): within two ulps of C's log1p, and as C's at the edges. It is
        # log(u) * (v / (u - 1)), u = 1 + v (Goldberg, 1991): the rounding
        # of 1 + v cancels out of the quotient. That gives -Infinity at -1,
        # where u is 0 (1 + v is exact near -1); v itself where 1 + v rounds
        # to 1, +-0 included; and infinities and NaN unchanged.
        #
        # @private
        def log1p_fallback(v)
          return v if v.nan? || v.infinite?

          u = 1.0 + v
          d = u - 1.0
          d.zero? ? v : Math.log(u) * (v / d)
        end

        # The size of a square matrix.
        #
        # @private
        def square!(name, a)
          raise ArgumentError, "#{name}: needs a square matrix, got #{a.shape.inspect}" unless a.ndim == 2 && a.shape[0] == a.shape[1]

          a.shape[0]
        end

        # @raise [ArgumentError] unless x is a float array
        # @private
        def float!(name, x)
          raise ArgumentError, "#{name} needs f32 or f64, got #{x.dtype}" if x.dtype == :i32
        end

        # @raise [ArgumentError] unless a and b have the same dtype
        # @private
        def same_dtype!(name, a, b)
          raise ArgumentError, "#{name}: dtypes differ: #{a.dtype}, #{b.dtype}" unless a.dtype == b.dtype
        end

        # [one, zero] in a dtype.
        #
        # @private
        def units(dtype) = (dtype == :i32) ? [1, 0] : [1.0, 0.0]

        # An integer wrapped around into the i32 range.
        #
        # @private
        def wrap32(v) = ((v - I32_MIN) % I32_RANGE) + I32_MIN
      end

      module_function

      # (see CPU.ir_kernels)
      def ir_kernels = Kernels

      # (see CPU.ir_dtype)
      def ir_dtype(x) = x.dtype
    end
  end
end
