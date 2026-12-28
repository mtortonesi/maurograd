module Maurograd
  module CUDA
    # Batch and group normalization, with their gradients: kernels that
    # compute what the CPU backend's do (ext/maurograd_cpu/nn_impl.h), the
    # statistics and sums in double, which only add up in another order.
    #
    # x [N, C, ...] is standardized in groups of elements: a channel of the
    # whole batch, or some channels of a sample. A sum over a group takes two
    # steps: blocks of threads each reduce a chunk of it, then a thread (or
    # a block) adds the chunks' sums. The elements are then computed, a
    # thread for each.
    #
    # What the forward kernels keep is the groups' statistics: their means
    # and inverse standard deviations, for the gradient (the standardized
    # input is quick to compute again), and their unbiased variances, for
    # batch normalization's running statistics.
    module Normalization
      # Where the elements of a normalization's groups, or of its cells (the
      # part of a group in one channel, which gamma and beta scale and
      # shift), are in x: element i of group q at
      # q * base + i / run * jump + i % run.
      #
      # - size: a group's elements; chunk: how many of them a block reduces;
      # - chunks: the blocks per group.
      Layout = Struct.new(:groups, :size, :base, :run, :jump, :chunk, :chunks) do
        # @return [Array<Integer>] what the kernels take of it
        def integers = [size, base, run, jump, chunk, chunks]
      end

      # The fewest elements worth a block of threads.
      MIN_CHUNK = 16 * BLOCK

      @functions = {}

      class << self
        # @param x [CUDA::Array] [N, C, H, W]
        # @param gamma [CUDA::Array] [C]
        # @param beta [CUDA::Array] [C]
        # @param eps [Numeric]
        # @return [Array(CUDA::Array, Array<CUDA::Array>)] the normalized x,
        #   and its #statistics, which #batchnorm2d_grad takes
        def batchnorm2d(x, gamma, beta, eps) = forward(x, gamma, beta, nil, eps)

        # @param g [CUDA::Array] the output gradient
        # @param x [CUDA::Array]
        # @param gamma [CUDA::Array]
        # @param statistics [Array<CUDA::Array>, nil] of x; computed if nil
        # @param eps [Numeric]
        # @return [Array<CUDA::Array>] [dx, dgamma, dbeta]
        def batchnorm2d_grad(g, x, gamma, statistics, eps) = backward(g, x, gamma, nil, statistics, eps)

        # @param x [CUDA::Array] [N, C, ...]
        # @param gamma [CUDA::Array] [C]
        # @param beta [CUDA::Array] [C]
        # @param groups [Integer]
        # @param eps [Numeric]
        # @return [Array(CUDA::Array, Array<CUDA::Array>)] (see #batchnorm2d)
        def group_norm(x, gamma, beta, groups, eps) = forward(x, gamma, beta, groups, eps)

        # @param g [CUDA::Array] the output gradient
        # @param x [CUDA::Array]
        # @param gamma [CUDA::Array]
        # @param groups [Integer]
        # @param statistics [Array<CUDA::Array>, nil] of x; computed if nil
        # @param eps [Numeric]
        # @return [Array<CUDA::Array>] [dx, dgamma, dbeta]
        def group_norm_grad(g, x, gamma, groups, statistics, eps) = backward(g, x, gamma, groups, statistics, eps)

        # @param x [CUDA::Array] [N, C, ...]
        # @param groups [Integer, nil] of a group normalization
        # @return [Array<CUDA::Array>] the groups' (each sample's, or, for
        #   nil, the channels') means, 1 / sqrt(biased variance + eps), and
        #   unbiased variances
        def statistics(x, groups, eps)
          check(x, groups)
          dtype = x.dtype
          layout = groups ? rows(x, groups) : cells(x, nil)
          count = layout.groups
          # (As the mean of no elements on the other backends.)
          return [Float::NAN, 0, 0].map { |v| CUDA.full([count], v, dtype) } if x.size.zero?

          blocks = count * layout.chunks
          moments, = run(:moments, dtype, [Ops.contiguous(x)], [[blocks, 2]], layout.integers, blocks)
          bits = [eps.to_f].pack("d").unpack1("q")
          run(:statistics, dtype, [moments], [[count]] * 3, [layout.size, layout.chunk, layout.chunks, bits], count)
            .tap { CUDA.release(moments) }
        end

        private

        def forward(x, gamma, beta, groups, eps)
          check(x, groups, gamma: gamma, beta: beta)
          x, gamma, beta = [x, gamma, beta].map { |a| Ops.contiguous(a) }
          stats = statistics(x, groups, eps)
          y, = run(:apply, x.dtype, [x, *stats.first(2), gamma, beta], [x.shape], channels(x, groups))
          [y, stats]
        end

        def backward(g, x, gamma, groups, stats, eps)
          check(x, groups, gamma: gamma)
          raise ArgumentError, "g should have x's dtype and shape #{x.shape.inspect}" unless g.dtype == x.dtype && g.shape == x.shape

          dtype = x.dtype
          c = x.shape[1]
          return [CUDA.full(x.shape, 0, dtype), CUDA.full([c], 0, dtype), CUDA.full([c], 0, dtype)] if x.size.zero?

          g, x, gamma = [g, x, gamma].map { |a| Ops.contiguous(a) }
          computed = stats ? nil : (stats = statistics(x, groups, eps))
          layout = cells(x, groups)
          per_group = groups ? c / groups : 1
          blocks = layout.groups * layout.chunks
          sums, = run(:products, dtype, [g, x, *stats.first(2)], [[blocks, 2]], [*layout.integers, per_group], blocks)
          # A channel's cells: one per sample, or one for the batch.
          samples = layout.groups / c
          dgamma, dbeta = run(:channels, dtype, [sums], [[c], [c]], [c, samples * layout.chunks, layout.chunks], c)
          if groups
            rows, = run(:rows, dtype, [sums, gamma], [[samples * groups, 2]], [per_group, layout.chunks, c], samples * groups)
            dx, = run(:group_grad, dtype, [g, x, *stats.first(2), gamma, rows], [x.shape], [*channels(x, groups), x.size / rows.shape[0]])
          else
            dx, = run(:batch_grad, dtype, [g, x, *stats.first(2), gamma, dgamma, dbeta], [x.shape], [*channels(x, groups), x.size / c])
          end
          CUDA.release(*[sums, rows, *computed].compact)
          [dx, dgamma, dbeta]
        end

        # A group normalization's groups: consecutive elements.
        def rows(x, groups)
          count = x.shape[0] * groups
          size = x.size / [count, 1].max
          layout(count, size, size, size, 0)
        end

        # The cells: the channels, of each sample or (groups nil) of the
        # batch, which are then the groups too.
        def cells(x, groups)
          n, c, *rest = x.shape
          area = rest.reduce(1, :*)
          groups ? layout(n * c, area, area, area, 0) : layout(c, n * area, area, area, c * area)
        end

        # Chunks as many as a thread's elements of one, if large.
        def layout(groups, size, base, run, jump)
          chunk = [MIN_CHUNK, BLOCK * Math.sqrt(size.fdiv(BLOCK)).ceil].max
          Layout.new(groups, size, base, run, jump, chunk, (size + chunk - 1) / chunk)
        end

        # What the elementwise kernels take: [elements, positions per
        # channel, C, elements per group (0: by channel)].
        def channels(x, groups)
          c = x.shape[1]
          area = x.shape.drop(2).reduce(1, :*)
          [x.size, area, c, groups ? area * c / groups : 0]
        end

        def check(x, groups, **vectors)
          raise ArgumentError, "x must be f32 or f64, got i32" if x.dtype == :i32
          raise ArgumentError, "x must be [N, C, ...], got shape #{x.shape.inspect}" if x.ndim < 2

          c = x.shape[1]
          vectors.each do |name, v|
            raise ArgumentError, "#{name} must be #{x.dtype}[#{c}], got #{v.dtype}#{v.shape.inspect}" unless v.dtype == x.dtype && v.shape == [c]
          end
          return if groups.nil? || (groups.positive? && (c % groups).zero?)

          raise ArgumentError, "#{c} channels do not split into #{groups} groups"
        end

        # What each kernel takes and gives: [arrays in, arrays out, integers];
        # :t is x's dtype.
        KERNELS = {
          moments: [%i[t], %i[f64], 6], statistics: [%i[f64], %i[t t t], 4], apply: [%i[t t t t t], %i[t], 4],
          products: [%i[t t t t], %i[f64], 7], channels: [%i[f64], %i[t t], 3], rows: [%i[f64 t], %i[t], 3],
          batch_grad: [%i[t t t t t t t], %i[t], 5], group_grad: [%i[t t t t t t], %i[t], 5]
        }.freeze
        private_constant :KERNELS

        def run(name, dtype, inputs, shapes, integers, blocks = nil)
          functions = @functions[dtype] ||= begin
            library = Compiler.default.compile(source(dtype))
            KERNELS.to_h do |kernel, (ins, outs, count)|
              ins, outs = [ins, outs].map { |list| list.map { |t| (t == :t) ? dtype : t } }
              [kernel, library.function("mg_norm_#{kernel}", ins, outs, count)]
            end
          end
          functions[name].run(inputs, shapes, integers, blocks)
        end

        def source(dtype) = [Emitter::PRELUDE, "#define MG_BLOCK #{BLOCK}", SOURCE.sub("MG_T", Codegen::Expressions::CTYPES.fetch(dtype))].join("\n")
      end

      # Each argument struct: the outputs, the inputs, the integers.
      SOURCE = <<~C
        typedef MG_T mg_t;

        /* Layout, and the element i of group q in x. */
        struct mg_layout { mg_int size, base, run, jump, chunk, chunks; };
        static __device__ __forceinline__ mg_int mg_at(const mg_layout &l, mg_int q, mg_int i)
        {
          return q * l.base + (i < l.run ? i : i / l.run * l.jump + i % l.run);
        }

        /* Each thread's a and b, added up over the block, in its thread 0. */
        static __device__ __forceinline__ void mg_add_block(double &a, double &b)
        {
          static __shared__ double as[MG_BLOCK], bs[MG_BLOCK];
          const int t = threadIdx.x;
          as[t] = a;
          bs[t] = b;
          for (int half = MG_BLOCK / 2; half > 0; half /= 2) {
            __syncthreads();
            if (t < half) {
              as[t] += as[t + half];
              bs[t] += bs[t + half];
            }
          }
          a = as[0];
          b = bs[0];
        }

        /* A block per chunk: its mean, and its sum of squared deviations.
         * Both from the deviations from the chunk's first element, so that
         * a mean large beside them costs no precision. */
        struct mg_moments_args { double *out; const mg_t *x; mg_layout l; };
        extern "C" __global__ void mg_norm_moments(mg_moments_args a)
        {
          const mg_int q = blockIdx.x / a.l.chunks, start = blockIdx.x % a.l.chunks * a.l.chunk;
          const mg_int left = a.l.size - start, n = left < a.l.chunk ? left : a.l.chunk;
          const double origin = a.x[mg_at(a.l, q, start)];
          double s = 0, ss = 0;
          for (mg_int i = threadIdx.x; i < n; i += MG_BLOCK) {
            const double d = a.x[mg_at(a.l, q, start + i)] - origin;
            s += d;
            ss += d * d;
          }
          mg_add_block(s, ss);
          if (threadIdx.x) return;
          a.out[2 * (mg_int)blockIdx.x] = origin + s / n;
          a.out[2 * (mg_int)blockIdx.x + 1] = ss - s * s / n;
        }

        /* A block per group: its mean, inverse standard deviation and
         * unbiased variance. */
        struct mg_statistics_args { mg_t *means, *invs, *variances; const double *moments; mg_int size, chunk, chunks; double eps; };
        extern "C" __global__ void mg_norm_statistics(mg_statistics_args a)
        {
          const double *m = a.moments + 2 * blockIdx.x * a.chunks;
          double s = 0, ss = 0;
          for (mg_int k = threadIdx.x; k < a.chunks; k += MG_BLOCK) {
            const double n = k + 1 < a.chunks ? a.chunk : a.size - k * a.chunk, d = m[2 * k] - m[0];
            s += n * d;
            ss += m[2 * k + 1] + n * d * d;
          }
          mg_add_block(s, ss);
          if (threadIdx.x) return;
          ss -= s * s / a.size;
          a.means[blockIdx.x] = (mg_t)(m[0] + s / a.size);
          a.invs[blockIdx.x] = (mg_t)(1.0 / sqrt(ss / a.size + a.eps));
          a.variances[blockIdx.x] = (mg_t)(ss / (a.size > 1 ? a.size - 1 : 1));
        }

        /* An element's channel and group (group_size 0: the channel), of n:
         * the last block may have more threads. */
        struct mg_channels { mg_int n, area, channels, group_size; };
        static __device__ __forceinline__ mg_int mg_element() { return (mg_int)blockIdx.x * blockDim.x + threadIdx.x; }
        static __device__ __forceinline__ mg_int mg_channel(const mg_channels &s, mg_int e) { return e / s.area % s.channels; }

        struct mg_apply_args { mg_t *y; const mg_t *x, *means, *invs, *gamma, *beta; mg_channels s; };
        extern "C" __global__ void mg_norm_apply(mg_apply_args a)
        {
          const mg_int e = mg_element();
          if (e >= a.s.n) return;
          const mg_int c = mg_channel(a.s, e), q = a.s.group_size ? e / a.s.group_size : c;
          a.y[e] = a.gamma[c] * ((a.x[e] - a.means[q]) * a.invs[q]) + a.beta[c];
        }

        /* A block per chunk of a cell: the sums of g x_hat and g. */
        struct mg_products_args { double *out; const mg_t *g, *x, *means, *invs; mg_layout l; mg_int cells; };
        extern "C" __global__ void mg_norm_products(mg_products_args a)
        {
          const mg_int cell = blockIdx.x / a.l.chunks, start = blockIdx.x % a.l.chunks * a.l.chunk;
          const mg_int left = a.l.size - start, n = left < a.l.chunk ? left : a.l.chunk;
          const mg_t mean = a.means[cell / a.cells], inv = a.invs[cell / a.cells];
          double sx = 0, s = 0;
          for (mg_int i = threadIdx.x; i < n; i += MG_BLOCK) {
            const mg_int at = mg_at(a.l, cell, start + i);
            const double g = a.g[at];
            const mg_t x_hat = (a.x[at] - mean) * inv;
            sx += g * x_hat;
            s += g;
          }
          mg_add_block(sx, s);
          if (threadIdx.x) return;
          a.out[2 * (mg_int)blockIdx.x] = sx;
          a.out[2 * (mg_int)blockIdx.x + 1] = s;
        }

        /* A block per channel: dgamma and dbeta, the sums of its cells'. */
        struct mg_channels_args { mg_t *dgamma, *dbeta; const double *sums; mg_int channels, count, chunks; };
        extern "C" __global__ void mg_norm_channels(mg_channels_args a)
        {
          double sx = 0, s = 0;
          for (mg_int i = threadIdx.x; i < a.count; i += MG_BLOCK) {
            const mg_int k = (i / a.chunks * a.channels + blockIdx.x) * a.chunks + i % a.chunks;
            sx += a.sums[2 * k];
            s += a.sums[2 * k + 1];
          }
          mg_add_block(sx, s);
          if (threadIdx.x) return;
          a.dgamma[blockIdx.x] = (mg_t)sx;
          a.dbeta[blockIdx.x] = (mg_t)s;
        }

        /* A block per group of a sample: the sums of dx_hat = gamma g and of
         * dx_hat x_hat. */
        struct mg_rows_args { mg_t *out; const double *sums; const mg_t *gamma; mg_int cells, chunks, channels; };
        extern "C" __global__ void mg_norm_rows(mg_rows_args a)
        {
          const mg_int first = blockIdx.x * a.cells;
          double s = 0, sx = 0;
          for (mg_int i = threadIdx.x; i < a.cells * a.chunks; i += MG_BLOCK) {
            const mg_int cell = first + i / a.chunks, k = cell * a.chunks + i % a.chunks;
            const double gamma = a.gamma[cell % a.channels];
            sx += gamma * a.sums[2 * k];
            s += gamma * a.sums[2 * k + 1];
          }
          mg_add_block(s, sx);
          if (threadIdx.x) return;
          a.out[2 * blockIdx.x] = (mg_t)s;
          a.out[2 * blockIdx.x + 1] = (mg_t)sx;
        }

        /* dx = gamma inv_std / m (m g - sum(g) - x_hat sum(g x_hat)) */
        struct mg_batch_grad_args { mg_t *dx; const mg_t *g, *x, *means, *invs, *gamma, *dgamma, *dbeta; mg_channels s; mg_int size; };
        extern "C" __global__ void mg_norm_batch_grad(mg_batch_grad_args a)
        {
          const mg_int e = mg_element();
          if (e >= a.s.n) return;
          const mg_int c = mg_channel(a.s, e);
          const mg_t inv = a.invs[c], x_hat = (a.x[e] - a.means[c]) * inv;
          const mg_t k = (mg_t)(a.gamma[c] * inv / (double)a.size);
          a.dx[e] = k * ((mg_t)a.size * a.g[e] - a.dbeta[c] - x_hat * a.dgamma[c]);
        }

        /* dx = inv_std / K (K dx_hat - sum(dx_hat) - x_hat sum(dx_hat x_hat)) */
        struct mg_group_grad_args { mg_t *dx; const mg_t *g, *x, *means, *invs, *gamma, *rows; mg_channels s; mg_int size; };
        extern "C" __global__ void mg_norm_group_grad(mg_group_grad_args a)
        {
          const mg_int e = mg_element();
          if (e >= a.s.n) return;
          const mg_int q = e / a.size;
          const mg_t inv = a.invs[q], x_hat = (a.x[e] - a.means[q]) * inv, size = (mg_t)a.size;
          a.dx[e] = inv / size * (size * a.gamma[mg_channel(a.s, e)] * a.g[e] - a.rows[2 * q] - x_hat * a.rows[2 * q + 1]);
        }
      C
      private_constant :SOURCE
    end
  end
end
