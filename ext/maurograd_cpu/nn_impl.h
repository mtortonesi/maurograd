/* The neural-network kernels for one float type, included by nn.c once per
 * type with T (float or double), SFX (f32 or f64) and GEMM
 * (cblas_sgemm or cblas_dgemm) defined. Every array is contiguous NCHW.
 * Statistics accumulate in double. */

#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, SFX)

/* col[row, k], row = (n*OH + oy)*OW + ox, k = (c*Kh + ky)*Kw + kx:
 * every value written, padding as zeros. The kernel columns inside the
 * input, [kx0, kx1), are found once per output column. */
static void FN(im2col)(const T *x, T *col, int N, int C, int H, int W, int Kh, int Kw,
                       int stride, int pad, int OH, int OW)
{
    const size_t K = (size_t)C * Kh * Kw;
    T *dst = col;
    for (int n = 0; n < N; n++)
        for (int oy = 0; oy < OH; oy++) {
            const int base_y = oy * stride - pad;
            for (int ox = 0; ox < OW; ox++, dst += K) {
                const int base_x = ox * stride - pad;
                const int kx0 = base_x < 0 ? -base_x : 0;
                const int kx1 = base_x + Kw > W ? W - base_x : Kw;
                T *d = dst;
                for (int c = 0; c < C; c++) {
                    const T *xc = x + (size_t)(n * C + c) * H * W;
                    for (int ky = 0; ky < Kh; ky++, d += Kw) {
                        const int iy = base_y + ky;
                        if ((unsigned)iy >= (unsigned)H || kx0 >= kx1) {
                            for (int kx = 0; kx < Kw; kx++) d[kx] = 0;
                            continue;
                        }
                        const T *src = xc + (size_t)iy * W + base_x;
                        for (int kx = 0; kx < kx0; kx++) d[kx] = 0;
                        for (int kx = kx0; kx < kx1; kx++) d[kx] = src[kx];
                        for (int kx = kx1; kx < Kw; kx++) d[kx] = 0;
                    }
                }
            }
        }
}

/* The adjoint of im2col: adds each row back into its receptive field
 * (padding dropped). dx must be zeroed. */
static void FN(col2im)(const T *dcol, T *dx, int N, int C, int H, int W, int Kh, int Kw,
                       int stride, int pad, int OH, int OW)
{
    const size_t K = (size_t)C * Kh * Kw;
    const T *src = dcol;
    for (int n = 0; n < N; n++)
        for (int oy = 0; oy < OH; oy++) {
            const int base_y = oy * stride - pad;
            for (int ox = 0; ox < OW; ox++, src += K) {
                const int base_x = ox * stride - pad;
                const int kx0 = base_x < 0 ? -base_x : 0;
                const int kx1 = base_x + Kw > W ? W - base_x : Kw;
                if (kx0 >= kx1) continue;
                const T *s = src;
                for (int c = 0; c < C; c++) {
                    T *dc = dx + (size_t)(n * C + c) * H * W;
                    for (int ky = 0; ky < Kh; ky++, s += Kw) {
                        const int iy = base_y + ky;
                        if ((unsigned)iy >= (unsigned)H) continue;
                        T *d = dc + (size_t)iy * W + base_x;
                        for (int kx = kx0; kx < kx1; kx++) d[kx] += s[kx];
                    }
                }
            }
        }
}

/* [rows, Cout] (row = (n*OH + oy)*OW + ox) <-> [N, Cout, OH, OW]. */
static void FN(rows_to_nchw)(const T *rows2d, T *out, int N, int Cout, int OH, int OW)
{
    const size_t plane = (size_t)OH * OW;
    for (int n = 0; n < N; n++)
        for (size_t p = 0; p < plane; p++) {
            const T *r = rows2d + ((size_t)n * plane + p) * Cout;
            T *o = out + (size_t)n * Cout * plane + p;
            for (int co = 0; co < Cout; co++) o[co * plane] = r[co];
        }
}

static void FN(nchw_to_rows)(const T *in, T *rows2d, int N, int Cout, int OH, int OW)
{
    const size_t plane = (size_t)OH * OW;
    for (int n = 0; n < N; n++)
        for (size_t p = 0; p < plane; p++) {
            T *r = rows2d + ((size_t)n * plane + p) * Cout;
            const T *i = in + (size_t)n * Cout * plane + p;
            for (int co = 0; co < Cout; co++) r[co] = i[co * plane];
        }
}

/* y = conv(x, w): im2col, then out2d [rows, Cout] = col . w^T, then NCHW. */
static void FN(conv2d)(const conv_args *a)
{
    const T *x = a->x;
    T *col = a->col, *out2d = a->tmp, *y = a->y;
    FN(im2col)(x, col, a->N, a->C, a->H, a->W, a->Kh, a->Kw, a->stride, a->pad, a->OH, a->OW);
    GEMM(CblasRowMajor, CblasNoTrans, CblasTrans, a->rows, a->Cout, a->K, 1, col, a->K, (const T *)a->w, a->K, 0, out2d, a->Cout);
    FN(rows_to_nchw)(out2d, y, a->N, a->Cout, a->OH, a->OW);
}

/* dw [Cout, K] = g2d^T . col, with col computed unless have_col. */
static void FN(conv2d_weight_grad)(const conv_args *a)
{
    T *col = a->col, *g2d = a->tmp;
    if (!a->have_col)
        FN(im2col)(a->x, col, a->N, a->C, a->H, a->W, a->Kh, a->Kw, a->stride, a->pad, a->OH, a->OW);
    FN(nchw_to_rows)(a->g, g2d, a->N, a->Cout, a->OH, a->OW);
    GEMM(CblasRowMajor, CblasTrans, CblasNoTrans, a->Cout, a->K, a->rows, 1, g2d, a->Cout, col, a->K, 0, a->y, a->K);
}

/* The transposed convolution: the input gradient of the convolution that
 * maps [N, Cout, OH, OW] to x's shape [N, Cin, H, W] with w [Cin, Cout,
 * Kh, Kw]. In conv_args terms the "convolution" has C = Cout channels of
 * size OH x OW and Cout = Cin output channels of size H x W:
 * dcol [rows, K] = x2d [rows, Cin] . w [Cin, K], then col2im into y. */
static void FN(conv_transpose2d)(const conv_args *a)
{
    T *x2d = a->tmp, *dcol = a->col;
    FN(nchw_to_rows)(a->g, x2d, a->N, a->Cout, a->OH, a->OW);
    GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans, a->rows, a->K, a->Cout, 1, x2d, a->Cout, (const T *)a->w, a->K, 0, dcol, a->K);
    memset(a->y, 0, sizeof(T) * (size_t)a->N * a->C * a->H * a->W);
    FN(col2im)(dcol, a->y, a->N, a->C, a->H, a->W, a->Kh, a->Kw, a->stride, a->pad, a->OH, a->OW);
}

/* Max pooling, padding cells counting as 0 (Maurograd's convention); ties
 * go to the first maximum in window order. argmax: the flat index into x
 * of each window's maximum, -1 for a padding cell. */
static void FN(maxpool2d)(const T *x, T *y, int32_t *argmax, int N, int C, int H, int W,
                          int kh, int kw, int stride, int pad, int OH, int OW)
{
    size_t o = 0;
    for (int nc = 0; nc < N * C; nc++) {
        const T *xp = x + (size_t)nc * H * W;
        const int32_t plane = nc * H * W;
        for (int oy = 0; oy < OH; oy++) {
            const int y0 = oy * stride - pad;
            for (int ox = 0; ox < OW; ox++, o++) {
                const int x0 = ox * stride - pad;
                T best = 0;
                int32_t best_i = -1;
                int first = 1;
                for (int ky = 0; ky < kh; ky++) {
                    const int iy = y0 + ky;
                    const int row_in = (unsigned)iy < (unsigned)H;
                    for (int kx = 0; kx < kw; kx++) {
                        const int ix = x0 + kx;
                        const int in = row_in && (unsigned)ix < (unsigned)W;
                        const T v = in ? xp[iy * W + ix] : 0;
                        if (first || v > best) {
                            best = v;
                            best_i = in ? plane + iy * W + ix : -1;
                            first = 0;
                        }
                    }
                }
                y[o] = best;
                argmax[o] = best_i;
            }
        }
    }
}

/* dx (zeroed, xsize elements) += g at each window's argmax. */
static void FN(maxpool2d_grad)(const T *g, const int32_t *argmax, size_t n, T *dx)
{
    for (size_t o = 0; o < n; o++)
        if (argmax[o] >= 0) dx[argmax[o]] += g[o];
}

/* Normalization of `rows` groups of K contiguous values each; channel c of
 * row r is (r % rows_per_sample... ) see callers: each value's channel is
 * given by chan(r, i). Shared by batch and group normalization through
 * the two layouts below. */

/* The mean of channel c of x [N, C, S], and the sum of the squared
 * deviations from it. */
static double FN(channel_mean)(const T *x, int c, int N, int C, size_t S, double *squares)
{
    double s = 0.0;
    for (int n = 0; n < N; n++) {
        const T *p = x + ((size_t)n * C + c) * S;
        for (size_t i = 0; i < S; i++) s += p[i];
    }
    const double mu = s / ((double)N * (double)S);
    double ss = 0.0;
    for (int n = 0; n < N; n++) {
        const T *p = x + ((size_t)n * C + c) * S;
        for (size_t i = 0; i < S; i++) { const double d = p[i] - mu; ss += d * d; }
    }
    *squares = ss;
    return mu;
}

/* The unbiased variance of m values, from their squared deviations. */
static T FN(unbiased)(double squares, double m) { return (T)(squares / (m > 1.0 ? m - 1.0 : 1.0)); }

/* The channels' means and unbiased variances [C]. */
static void FN(batchnorm_statistics)(const T *x, T *mean_out, T *var_out, int N, int C, size_t S)
{
    for (int c = 0; c < C; c++) {
        double ss;
        mean_out[c] = (T)FN(channel_mean)(x, c, N, C, S, &ss);
        var_out[c] = FN(unbiased)(ss, (double)N * (double)S);
    }
}

/* Batch normalization of x [N, C, S] with the batch's statistics (biased
 * variance): x_hat = (x - mean) inv_std, y = gamma x_hat + beta (beta may
 * be NULL). inv_std [C]; mean and var [C] as batchnorm_statistics'. */
static void FN(batchnorm)(const T *x, const T *gamma, const T *beta, double eps, T *y, T *xhat, T *inv_out,
                          T *mean_out, T *var_out, int N, int C, size_t S)
{
    const double m = (double)N * (double)S;
    for (int c = 0; c < C; c++) {
        double ss;
        const double mu = FN(channel_mean)(x, c, N, C, S, &ss);
        const T inv_std = (T)(1.0 / sqrt(ss / m + eps));
        const T g = gamma[c], b = beta ? beta[c] : 0, tmu = (T)mu;
        for (int n = 0; n < N; n++) {
            const size_t off = ((size_t)n * C + c) * S;
            for (size_t i = 0; i < S; i++) {
                const T xh = (x[off + i] - tmu) * inv_std;
                xhat[off + i] = xh;
                y[off + i] = g * xh + b;
            }
        }
        inv_out[c] = inv_std;
        mean_out[c] = tmu;
        var_out[c] = FN(unbiased)(ss, m);
    }
}

/* Its gradient with the batch statistics depending on x: per channel,
 * dgamma = sum(g x_hat), dbeta = sum(g),
 * dx = gamma inv_std / m (m g - sum(g) - x_hat sum(g x_hat)). */
static void FN(batchnorm_grad)(const T *g, const T *xhat, const T *inv, const T *gamma, T *dx, T *dgamma, T *dbeta,
                               int N, int C, size_t S)
{
    const double m = (double)N * (double)S;
    for (int c = 0; c < C; c++) {
        double sum_d = 0.0, sum_dx = 0.0;
        for (int n = 0; n < N; n++) {
            const size_t off = ((size_t)n * C + c) * S;
            for (size_t i = 0; i < S; i++) {
                sum_d += g[off + i];
                sum_dx += (double)g[off + i] * xhat[off + i];
            }
        }
        dgamma[c] = (T)sum_dx;
        dbeta[c] = (T)sum_d;
        const T k = (T)(gamma[c] * inv[c] / m), tm = (T)m, tsd = (T)sum_d, tsdx = (T)sum_dx;
        for (int n = 0; n < N; n++) {
            const size_t off = ((size_t)n * C + c) * S;
            for (size_t i = 0; i < S; i++) dx[off + i] = k * (tm * g[off + i] - tsd - xhat[off + i] * tsdx);
        }
    }
}

/* Group normalization of x [N, C, S], C in G groups of Cg channels: each
 * (sample, group) is one contiguous row of K = Cg S values with its own
 * statistics. inv_std [N * G]. */
static void FN(group_norm)(const T *x, const T *gamma, const T *beta, double eps, T *y, T *xhat, T *inv_out,
                           int N, int C, int G, size_t S)
{
    const int Cg = C / G;
    const size_t K = (size_t)Cg * S;
    for (size_t r = 0; r < (size_t)N * G; r++) {
        const size_t off = r * K;
        double s = 0.0;
        for (size_t i = 0; i < K; i++) s += x[off + i];
        const double mu = s / (double)K;
        double ss = 0.0;
        for (size_t i = 0; i < K; i++) { const double d = x[off + i] - mu; ss += d * d; }
        const T inv_std = (T)(1.0 / sqrt(ss / (double)K + eps)), tmu = (T)mu;
        inv_out[r] = inv_std;
        const int c0 = (int)(r % G) * Cg;
        for (int j = 0; j < Cg; j++) {
            const T gm = gamma[c0 + j], b = beta ? beta[c0 + j] : 0;
            const size_t o = off + (size_t)j * S;
            for (size_t i = 0; i < S; i++) {
                const T xh = (x[o + i] - tmu) * inv_std;
                xhat[o + i] = xh;
                y[o + i] = gm * xh + b;
            }
        }
    }
}

/* Its gradient: per channel dgamma = sum(g x_hat), dbeta = sum(g); per
 * row, with dxhat = g gamma[c]:
 * dx = inv_std / K (K dxhat - sum(dxhat) - x_hat sum(dxhat x_hat)). */
static void FN(group_norm_grad)(const T *g, const T *xhat, const T *inv, const T *gamma, T *dx, T *dgamma, T *dbeta,
                                int N, int C, int G, size_t S)
{
    const int Cg = C / G;
    const size_t K = (size_t)Cg * S;
    double *acc_g = ruby_xcalloc((size_t)C, sizeof(double)), *acc_b = ruby_xcalloc((size_t)C, sizeof(double));
    for (size_t r = 0; r < (size_t)N * G; r++) {
        const size_t off = r * K;
        const int c0 = (int)(r % G) * Cg;
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < Cg; j++) {
            const size_t o = off + (size_t)j * S;
            double cg = 0.0, cb = 0.0;
            for (size_t i = 0; i < S; i++) {
                const double d = g[o + i];
                cb += d;
                cg += d * xhat[o + i];
            }
            acc_g[c0 + j] += cg;
            acc_b[c0 + j] += cb;
            s1 += gamma[c0 + j] * cb;
            s2 += gamma[c0 + j] * cg;
        }
        const T k = inv[r] / (T)K, tK = (T)K, ts1 = (T)s1, ts2 = (T)s2;
        for (int j = 0; j < Cg; j++) {
            const T gm = gamma[c0 + j];
            const size_t o = off + (size_t)j * S;
            for (size_t i = 0; i < S; i++) dx[o + i] = k * (tK * gm * g[o + i] - ts1 - xhat[o + i] * ts2);
        }
    }
    for (int c = 0; c < C; c++) { dgamma[c] = (T)acc_g[c]; dbeta[c] = (T)acc_b[c]; }
    ruby_xfree(acc_g);
    ruby_xfree(acc_b);
}

#undef FN
#undef CAT
#undef CAT_
