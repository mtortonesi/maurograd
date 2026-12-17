#include "ruby.h"
#include "ruby/thread.h"
#include "numo/narray.h"

/* The first element of a Numo array's data. A view (a slice such as
 * x[3...6, false]) shares its parent's buffer, which
 * na_get_pointer_for_read/write return the start of: its own elements
 * begin na_get_offset bytes in. A contiguous view with an offset passes
 * the contiguity checks, so without the offset its elements would be read
 * from the parent's first ones. */
#define na_data_for_read(v) ((void *)(na_get_pointer_for_read(v) + na_get_offset(v)))
#define na_data_for_write(v) ((void *)(na_get_pointer_for_write(v) + na_get_offset(v)))

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>

#ifdef MAUROGRAD_USE_ACCELERATE
#include <Accelerate/Accelerate.h>  // Apple Accelerate (cblas_*)
#define MAUROGRAD_BLAS_NAME "accelerate"
#else
#include <cblas.h>   // OpenBLAS (cblas_*)
#define MAUROGRAD_BLAS_NAME "openblas"
#endif

/*
 * Minimal helpers: type checks and pointer access.
 * NB: use the Numo API to get pointers BEFORE releasing the GVL.
 */

static VALUE mMaurograd;
static VALUE mExt;
static VALUE cNumo;
static VALUE cNArray_;
static VALUE cSFloat_;
static VALUE cInt32_;
static ID id_zeros;
static ID id_col;
static VALUE sym_col;


/* ---------- Helper functions ---------- */
#include <math.h>

/* Whether any of the n floats is NaN or infinite: x * 0 is 0 for finite x
 * and NaN otherwise, so the sum of those is NaN exactly when one is. No
 * branch in the loop, and eight partial sums, so that it vectorizes. */
static inline int any_nonfinite(const float *p, size_t n) {
    float acc[8] = {0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; l++) acc[l] += p[i + l] * 0.0f;
    for (; i < n; i++) acc[0] += p[i] * 0.0f;
    float total = 0.0f;
    for (int l = 0; l < 8; l++) total += acc[l];
    return total != total;
}

static inline VALUE sfloat_new_2d(size_t row, size_t col)
{
    size_t shape[2] = { row, col };
    return nary_new(cSFloat_, 2, shape);
}

static inline VALUE sfloat_new_4d(size_t a, size_t b, size_t c, size_t d) {
    size_t shape[4] = { a, b, c, d };
    return nary_new(cSFloat_, 4, shape);
}

static inline int sz_to_int(size_t v, const char *name)
{
    if (v > (size_t)INT_MAX) {
        rb_raise(rb_eArgError, "%s too large: %zu > INT_MAX", name, v);
    }
    return (int)v;
}

/* The kernels read raw float32 memory in row-major order, so every array
 * they read must be a contiguous Numo::SFloat: a strided view (a slice, a
 * transpose) would be read as if it were contiguous, giving wrong values or
 * reading past the end of its buffer. */
static void check_sfloat_contiguous(VALUE v, const char *name)
{
    if (!rb_obj_is_kind_of(v, cSFloat_)) rb_raise(rb_eTypeError, "%s must be Numo::SFloat", name);
    if (!RTEST(na_check_contiguous(v))) rb_raise(rb_eArgError, "%s must be contiguous", name);
}

/* Sliding-window parameters shared by conv and im2col/col2im. stride 0 would
 * divide by zero when computing the output size: a crash on x86, and silently
 * wrong shapes on ARM, where integer division by zero returns 0. */
static void check_window_params(int kh, int kw, int stride, int pad)
{
    if (kh <= 0 || kw <= 0) rb_raise(rb_eArgError, "kernel size must be positive, got %dx%d", kh, kw);
    if (stride <= 0) rb_raise(rb_eArgError, "stride must be positive, got %d", stride);
    if (pad < 0) rb_raise(rb_eArgError, "padding must be >= 0, got %d", pad);
}

/* ---------- reusable GEMM (row-major) ---------- */

static inline void sgemm_rowmajor_nt(int M, int N, int K,
                                    const float *A, const float *B, float *C,
                                    int B_rows, int B_cols)
{
    // C = A * B^T, where:
    // A: (M,K) row-major
    // B: (N,K) row-major  (so B^T is (K,N))
    // C: (M,N) row-major
    //
    // Here B is stored as (N,K) row-major contiguous (B_rows=N, B_cols=K).
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    cblas_sgemm(CblasRowMajor,
                CblasNoTrans, CblasTrans,
                M, N, K,
                alpha,
                A, K,          // lda = K
                B, B_cols,     // ldb = K (num columns of B as stored)
                beta,
                C, N);         // ldc = N
}


/* ---------- reusable GEMM (row-major) ---------- */

static inline void im2col_f32(const float *x, float *col, int N, int C, int H,
                              int W, int Kh, int Kw, int stride, int pad,
                              int OH, int OW)
{
  // col[row, k] with row = ((n*OH + oy)*OW + ox) and k = c*(Kh*Kw) + ky*Kw + kx
  // (channel-major). Every value is written, the padding's as zeros. The
  // kernel columns inside the input, [kx0, kx1), are found once per output
  // column, so that the innermost loop is a plain copy.
  const int K = C*Kh*Kw;

  float *dst = col;
  for (int n = 0; n < N; n++) {
    for (int oy = 0; oy < OH; oy++) {
      const int base_y = oy * stride - pad;
      for (int ox = 0; ox < OW; ox++, dst += K) {
        const int base_x = ox * stride - pad;
        const int kx0 = base_x < 0 ? -base_x : 0;
        const int kx1 = base_x + Kw > W ? W - base_x : Kw;

        float *d = dst;
        for (int c = 0; c < C; c++) {
          const float *xc = x + (size_t)(n * C + c) * H * W;
          for (int ky = 0; ky < Kh; ky++, d += Kw) {
            const int iy = base_y + ky;
            if ((unsigned)iy >= (unsigned)H || kx0 >= kx1) {
              memset(d, 0, sizeof(float) * (size_t)Kw);
              continue;
            }
            const float *src = xc + iy * W + base_x;
            for (int kx = 0; kx < kx0; kx++) d[kx] = 0.0f;
            for (int kx = kx0; kx < kx1; kx++) d[kx] = src[kx];
            for (int kx = kx1; kx < Kw; kx++) d[kx] = 0.0f;
          }
        }
      }
    }
  }
}

static inline void col2im_f32(const float *dcol, float *dx, int N, int C, int H,
                              int W, int Kh, int Kw, int stride, int pad,
                              int OH, int OW)
{
    // The adjoint of im2col_f32: adds each row's values back into the
    // receptive field they came from (padding cells dropped), with the same
    // per-column range of kernel columns inside the input.
    memset(dx, 0, sizeof(float) * (size_t)N * (size_t)C * (size_t)H * (size_t)W);

    const int K = C * Kh * Kw;
    const float *src = dcol;
    for (int n = 0; n < N; n++) {
        for (int oy = 0; oy < OH; oy++) {
            const int base_y = oy * stride - pad;
            for (int ox = 0; ox < OW; ox++, src += K) {
                const int base_x = ox * stride - pad;
                const int kx0 = base_x < 0 ? -base_x : 0;
                const int kx1 = base_x + Kw > W ? W - base_x : Kw;
                if (kx0 >= kx1) continue;

                const float *s = src;
                for (int c = 0; c < C; c++) {
                    float *dc = dx + (size_t)(n * C + c) * H * W;
                    for (int ky = 0; ky < Kh; ky++, s += Kw) {
                        const int iy = base_y + ky;
                        if ((unsigned)iy >= (unsigned)H) continue;
                        float *d = dc + iy * W + base_x;
                        for (int kx = kx0; kx < kx1; kx++) d[kx] += s[kx];
                    }
                }
            }
        }
    }
}

/* ---------- conv2d_forward worker (runs w/o GVL) ---------- */

typedef struct {
    const float *x;      // [N,C,H,W]
    const float *w;      // [Cout,Cin,Kh,Kw]
    const float *bias;   // [Cout] or NULL

    float *col;          // [rows,K]
    float *out2d;        // [rows,Cout]
    float *out;          // [N,Cout,OH,OW]

    int N, C, H, W;
    int Cout, Cin, Kh, Kw;
    int stride, pad;
    int OH, OW;
    int rows, K;
} conv2d_fwd_args;

static void* conv2d_forward_nogvl(void *ptr)
{
    conv2d_fwd_args *a = (conv2d_fwd_args*)ptr;

    const int N   = a->N;
    const int C   = a->C;
    const int H   = a->H;
    const int W   = a->W;
    const int Cout = a->Cout;
    const int Kh  = a->Kh;
    const int Kw  = a->Kw;
    const int stride = a->stride;
    const int pad    = a->pad;
    const int OH  = a->OH;
    const int OW  = a->OW;
    const int rows = a->rows;
    const int K    = a->K;

    const float *x = a->x;
    const float *w = a->w;

    float *col  = a->col;
    float *out2d = a->out2d;
    float *out  = a->out;

    /* 1) im2col: col[rows, K] */
    im2col_f32(x, col, N, C, H, W, Kh, Kw, stride, pad, OH, OW);

    // 2) GEMM: out2d = col (rows,K) * w_flat^T
    // w is [Cout,Cin,Kh,Kw] contiguous => treat as w_flat [Cout,K] row-major
    sgemm_rowmajor_nt(rows, Cout, K, col, w, out2d, Cout, K);

    // 3) Scatter + bias into out[N,Cout,OH,OW] (NCHW contiguous)
    // out index: (((n*Cout + co)*OH + oy)*OW + ox)
    if (a->bias) {
        const float *b = a->bias;
        int r = 0;
        for (int n = 0; n < N; n++) {
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++, r++) {
                    const int out_base = ((n * Cout) * OH + oy) * OW + ox;
                    for (int co = 0; co < Cout; co++) {
                        out[out_base + co * OH * OW] = out2d[r * Cout + co] + b[co];
                    }
                }
            }
        }
    } else {
        int r = 0;
        for (int n = 0; n < N; n++) {
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++, r++) {
                    const int out_base = ((n * Cout) * OH + oy) * OW + ox;
                    for (int co = 0; co < Cout; co++) {
                        out[out_base + co * OH * OW] = out2d[r * Cout + co];
                    }
                }
            }
        }
    }

    return NULL;
}

/* ---------- Maurograd::Ext.conv2d_forward ---------- */

static VALUE mg_conv2d_forward(VALUE self,
                               VALUE vx,
                               VALUE vw,
                               VALUE vbias,   // nil ok
                               VALUE vstride,
                               VALUE vpad,
                               VALUE workspace)
{
    // Basic type checks
    if (!rb_obj_is_kind_of(vx, cNArray_)) rb_raise(rb_eTypeError, "x must be Numo::NArray");
    if (!rb_obj_is_kind_of(vw, cNArray_)) rb_raise(rb_eTypeError, "w must be Numo::NArray");
    if (!rb_obj_is_kind_of(vx, cSFloat_)) rb_raise(rb_eArgError, "x must be Numo::SFloat");
    if (!rb_obj_is_kind_of(vw, cSFloat_)) rb_raise(rb_eArgError, "w must be Numo::SFloat");
    if (vbias != Qnil && !rb_obj_is_kind_of(vbias, cSFloat_)) rb_raise(rb_eArgError, "bias must be Numo::SFloat or nil");
    check_sfloat_contiguous(vx, "x");
    check_sfloat_contiguous(vw, "w");
    if (vbias != Qnil) check_sfloat_contiguous(vbias, "bias");

    narray_t *nx, *nw;
    GetNArray(vx, nx);
    GetNArray(vw, nw);

    // Dim checks
    if (nx->ndim != 4) rb_raise(rb_eArgError, "x must be 4D (NCHW)");
    if (nw->ndim != 4) rb_raise(rb_eArgError, "w must be 4D (Cout,Cin,Kh,Kw)");

    const int stride = NUM2INT(vstride);
    const int pad    = NUM2INT(vpad);

    // Shapes (size_t -> int with bounds assumption)
    const int N = sz_to_int(nx->shape[0], "N");
    const int C = sz_to_int(nx->shape[1], "C");
    const int H = sz_to_int(nx->shape[2], "H");
    const int W = sz_to_int(nx->shape[3], "W");

    const int Cout = sz_to_int(nw->shape[0], "Cout");
    const int Cin  = sz_to_int(nw->shape[1], "Cin");
    const int Kh   = sz_to_int(nw->shape[2], "Kh");
    const int Kw   = sz_to_int(nw->shape[3], "Kw");

    if (Cin != C) rb_raise(rb_eArgError, "channel mismatch: x.C=%d, w.Cin=%d", C, Cin);
    check_window_params(Kh, Kw, stride, pad);

    if (vbias != Qnil) {
        narray_t *nb;
        GetNArray(vbias, nb);
        if (nb->ndim != 1 || (int)nb->shape[0] != Cout) {
            rb_raise(rb_eArgError, "bias must have shape [Cout]");
        }
    }

    const int OH = (H + 2*pad - Kh) / stride + 1;
    const int OW = (W + 2*pad - Kw) / stride + 1;
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) rb_raise(rb_eArgError, "invalid input shape");
    if (OH <= 0 || OW <= 0) rb_raise(rb_eArgError, "invalid output shape (OH/OW <= 0)");

    if ((size_t)N * (size_t)OH * (size_t)OW > (size_t)INT_MAX)
      rb_raise(rb_eArgError, "rows too large");
    if ((size_t)C * (size_t)Kh * (size_t)Kw > (size_t)INT_MAX)
      rb_raise(rb_eArgError, "K too large");

    const int rows = N * OH * OW;
    const int K    = C * Kh * Kw;

    // Allocate the output [N,Cout,OH,OW] and the temporary buffers
    // col [rows, K] and out2d [rows, Cout] as NArrays, so Ruby's GC manages them.
    VALUE vcol = sfloat_new_2d(rows, K);
    VALUE vout2 = sfloat_new_2d(rows, Cout);
    VALUE vout = sfloat_new_4d(N, Cout, OH, OW);

    // Pointers (get them BEFORE releasing GVL)
    const float *x = (const float*)na_data_for_read(vx);
    const float *w = (const float*)na_data_for_read(vw);

    const float *b = NULL;
    if (vbias != Qnil) {
        // Shape already checked above: bias is [Cout].
        b = (const float*)na_data_for_read(vbias);
    }

    float *col  = (float*)na_data_for_write(vcol);
    float *out2d = (float*)na_data_for_write(vout2);
    float *out  = (float*)na_data_for_write(vout);

    conv2d_fwd_args args;
    args.x = x; args.w = w; args.bias = b;
    args.col = col; args.out2d = out2d; args.out = out;
    args.N=N; args.C=C; args.H=H; args.W=W;
    args.Cout=Cout; args.Cin=Cin; args.Kh=Kh; args.Kw=Kw;
    args.stride=stride; args.pad=pad;
    args.OH=OH; args.OW=OW;
    args.rows=rows; args.K=K;

    /* We tell the GC not to touch vcol and vout2. Theoretically not needed, but
     * an extra check is never wrong. */
    RB_GC_GUARD(vcol);
    RB_GC_GUARD(vout2);
    RB_GC_GUARD(vout);

    /* Run without GVL */
    rb_thread_call_without_gvl(conv2d_forward_nogvl, &args, RUBY_UBF_IO, NULL);

    /* Save col in workspace */
    rb_hash_aset(workspace, ID2SYM(rb_intern("col")), vcol);

    return vout;
}


/* ---------- support functions for backward ---------- */

static inline void pack_dout2d_nchw(const float* dout, float* dout2d,
                                    int N, int Cout, int OH, int OW)
{
    int r = 0;
    for (int n = 0; n < N; n++) {
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++, r++) {
                // dout layout: (((n*Cout + co)*OH + oy)*OW + ox)
                const int base = ((n * Cout) * OH + oy) * OW + ox;
                for (int co = 0; co < Cout; co++) {
                    dout2d[r * Cout + co] = dout[base + co * OH * OW];
                }
            }
        }
    }
}

static inline void reduce_dbias(const float* dout2d, float* db, int rows, int Cout)
{
    memset(db, 0, sizeof(float) * (size_t)Cout);
    for (int r = 0; r < rows; r++) {
        const float *p = dout2d + r * Cout;
        for (int co = 0; co < Cout; co++) db[co] += p[co];
    }
}

typedef struct {
    // inputs
    const float *x;     // [N,C,H,W]
    const float *w;     // [Cout,C,Kh,Kw] contiguous => treat as [Cout,K]
    const float *dout;  // [N,Cout,OH,OW]

    // temps
    float *dout2d; // [rows,Cout] (may be NULL if not needed)
    float *col;    // [rows,K]    (may be NULL if not needed)
    float *dcol;   // [rows,K]    (may be NULL if not needed)

    // outputs
    float *dx;     // [N,C,H,W] (may be NULL)
    float *dw;     // [Cout,K]  (may be NULL) but stored into [Cout,C,Kh,Kw] memory
    float *db;     // [Cout]    (may be NULL)

    // dims
    int N, C, H, W;
    int Cout, Kh, Kw;
    int OH, OW;
    int rows, K;
    int stride, pad;

    int want_dx, want_dw, want_db;

    bool have_col;

    // Non-finite guard: checked after each step, surfaced as a Ruby exception.
    int bad;        // 0 ok, 1 found non-finite
    int bad_where;  // 1=dout2d, 2=dw, 3=dcol, 4=dx, 5=db
} conv2d_bwd_args;


static void* conv2d_backward_nogvl(void *ptr)
{
    conv2d_bwd_args *a = (conv2d_bwd_args*)ptr;

    // Precondition: if anything is needed, dout2d must exist.
    if ((a->want_dx || a->want_dw || a->want_db) && !a->dout2d) {
        return NULL; // should never actually get here
    }


    // 1) pack dout -> dout2d
    pack_dout2d_nchw(a->dout, a->dout2d, a->N, a->Cout, a->OH, a->OW);



    // 2) db
    if (a->want_db && a->db) {
        reduce_dbias(a->dout2d, a->db, a->rows, a->Cout);
    }

    if (a->want_db && a->db) {
        if (any_nonfinite(a->db, (size_t)a->Cout)) {
            a->bad = 1; a->bad_where = 5; return NULL;
        }
    }

    // 3) dw
    if (a->want_dw && a->dw) {
        // dw needs col.
        if (a->col) {
            if (!a->have_col) {
                im2col_f32(a->x, a->col,
                           a->N, a->C, a->H, a->W,
                           a->Kh, a->Kw,
                           a->stride, a->pad,
                           a->OH, a->OW);
            }

            cblas_sgemm(CblasRowMajor,
                        CblasTrans, CblasNoTrans,
                        a->Cout, a->K, a->rows,
                        1.0f,
                        a->dout2d, a->Cout,
                        a->col, a->K,
                        0.0f,
                        a->dw, a->K);
        }
        // No early return here: if col were NULL, it's better to leave dw
        // uncomputed than to crash, but this should never actually happen
        // (the caller guarantees col is allocated whenever want_dw is set).
    }

    if (a->want_dw && a->dw) {
        if (any_nonfinite(a->dw, (size_t)a->Cout * (size_t)a->K)) {
            a->bad = 1; a->bad_where = 2; return NULL;
        }
    }

    // 4) dx
    if (a->want_dx && a->dx) {
        // dx does NOT need col; it needs dcol.
        if (a->dcol) {
            cblas_sgemm(CblasRowMajor,
                        CblasNoTrans, CblasNoTrans,
                        a->rows, a->K, a->Cout,
                        1.0f,
                        a->dout2d, a->Cout,
                        a->w, a->K,
                        0.0f,
                        a->dcol, a->K);


            col2im_f32(a->dcol, a->dx,
                       a->N, a->C, a->H, a->W,
                       a->Kh, a->Kw,
                       a->stride, a->pad,
                       a->OH, a->OW);

            if (a->want_dx && a->dx) {
                if (any_nonfinite(a->dx, (size_t)a->N * (size_t)a->C * (size_t)a->H * (size_t)a->W)) {
                    a->bad = 1; a->bad_where = 4; return NULL;
                }
            }
        }
        // no early return
    }



    return NULL;
}


/* ---------- Maurograd::Ext.conv2d_backward ---------- */

static VALUE mg_conv2d_backward(VALUE self, VALUE vx, VALUE vw, VALUE vdout,
                                VALUE vstride, VALUE vpad,
                                VALUE vwant_dx, VALUE vwant_dw, VALUE vwant_db,
                                VALUE workspace)
{
    // type checks
    if (!rb_obj_is_kind_of(vx, cNArray_) || !rb_obj_is_kind_of(vx, cSFloat_))
        rb_raise(rb_eTypeError, "x must be Numo::SFloat");
    if (!rb_obj_is_kind_of(vw, cNArray_) || !rb_obj_is_kind_of(vw, cSFloat_))
        rb_raise(rb_eTypeError, "w must be Numo::SFloat");
    if (!rb_obj_is_kind_of(vdout, cNArray_) || !rb_obj_is_kind_of(vdout, cSFloat_))
        rb_raise(rb_eTypeError, "dout must be Numo::SFloat");
    check_sfloat_contiguous(vx, "x");
    check_sfloat_contiguous(vw, "w");
    check_sfloat_contiguous(vdout, "dout");

    narray_t *nx, *nw, *ndout;
    GetNArray(vx, nx);
    GetNArray(vw, nw);
    GetNArray(vdout, ndout);

    if (nx->ndim != 4)   rb_raise(rb_eArgError, "x must be 4D [N,C,H,W]");
    if (nw->ndim != 4)   rb_raise(rb_eArgError, "w must be 4D [Cout,C,Kh,Kw]");
    if (ndout->ndim != 4)rb_raise(rb_eArgError, "dout must be 4D [N,Cout,OH,OW]");

    const int stride = NUM2INT(vstride);
    const int pad    = NUM2INT(vpad);

    const int want_dx = RTEST(vwant_dx) ? 1 : 0;
    const int want_dw = RTEST(vwant_dw) ? 1 : 0;
    const int want_db = RTEST(vwant_db) ? 1 : 0;

    // shapes
    const int N   = sz_to_int(nx->shape[0], "N");
    const int C   = sz_to_int(nx->shape[1], "C");
    const int H   = sz_to_int(nx->shape[2], "H");
    const int W   = sz_to_int(nx->shape[3], "W");

    const int Cout = sz_to_int(nw->shape[0], "Cout");
    const int Cin  = sz_to_int(nw->shape[1], "Cin");
    const int Kh   = sz_to_int(nw->shape[2], "Kh");
    const int Kw   = sz_to_int(nw->shape[3], "Kw");

    if (Cin != C) rb_raise(rb_eArgError, "channel mismatch: x.C=%d, w.Cin=%d", C, Cin);

    const int dN    = sz_to_int(ndout->shape[0], "dout.N");
    const int dCout = sz_to_int(ndout->shape[1], "dout.Cout");
    const int OH    = sz_to_int(ndout->shape[2], "OH");
    const int OW    = sz_to_int(ndout->shape[3], "OW");

    if (dN != N)       rb_raise(rb_eArgError, "dout N mismatch: %d vs %d", dN, N);
    if (dCout != Cout) rb_raise(rb_eArgError, "dout Cout mismatch: %d vs %d", dCout, Cout);
    check_window_params(Kh, Kw, stride, pad);

    // expected OH/OW sanity
    const int exp_OH = (H + 2*pad - Kh) / stride + 1;
    const int exp_OW = (W + 2*pad - Kw) / stride + 1;
    if (OH != exp_OH || OW != exp_OW) {
        rb_raise(rb_eArgError, "dout OH/OW mismatch: got (%d,%d), expected (%d,%d)",
                 OH, OW, exp_OH, exp_OW);
    }

    const int rows = N * OH * OW;
    const int K    = C * Kh * Kw;

    // Allocate outputs (or nil)
    VALUE vdx = Qnil, vdw = Qnil, vdb = Qnil;

    if (want_dx) {
        vdx = sfloat_new_4d(N, C, H, W);
        float *dx = (float*)na_data_for_write(vdx);
        memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    }
    if (want_dw) {
        vdw = sfloat_new_4d(Cout, C, Kh, Kw);
        float *dwp = (float*)na_data_for_write(vdw);
        memset(dwp, 0, sizeof(float) * (size_t)Cout * (size_t)C * (size_t)Kh * (size_t)Kw);
    }
    if (want_db) {
        size_t args[1] = { (size_t)(Cout) };
        vdb = nary_new(cSFloat_, 1, args);
        float *dbp = (float*)na_data_for_write(vdb);
        memset(dbp, 0, sizeof(float) * (size_t)Cout);
    }

    // Allocate temporaries as needed
    VALUE vdout2d = Qnil;
    VALUE vdcol   = Qnil;

    if (want_dx || want_dw || want_db) {
        vdout2d = sfloat_new_2d(rows, Cout);
        float *dout2d = (float*)na_data_for_write(vdout2d);
        memset(dout2d, 0, sizeof(float) * (size_t)(rows * Cout));
    }
    if (want_dx) {
        vdcol = sfloat_new_2d(rows, K);
        float *dcol = (float*)na_data_for_write(vdcol);
        memset(dcol, 0, sizeof(float) * (size_t)(rows * K));
    }

    // Get pointers BEFORE releasing GVL
    const float *x    = (const float*)na_data_for_read(vx);
    const float *w    = (const float*)na_data_for_read(vw);
    const float *dout = (const float*)na_data_for_read(vdout);

    float *dout2d = (vdout2d == Qnil) ? NULL : (float*)na_data_for_write(vdout2d);
    float *dcol   = (vdcol   == Qnil) ? NULL : (float*)na_data_for_write(vdcol);

    float *dx = (vdx == Qnil) ? NULL : (float*)na_data_for_write(vdx);
    float *dw = (vdw == Qnil) ? NULL : (float*)na_data_for_write(vdw);
    float *db = (vdb == Qnil) ? NULL : (float*)na_data_for_write(vdb);

    VALUE ws_col = rb_hash_aref(workspace, sym_col);

    int have_col = 0;
    if (ws_col != Qnil) {
        // Deve essere SFloat 2D [rows, K]
        if (rb_obj_is_kind_of(ws_col, cNArray_) &&
            rb_obj_is_kind_of(ws_col, cSFloat_)) {
            narray_t *nws;
            GetNArray(ws_col, nws);
            if (nws->ndim == 2) {
                int r0 = sz_to_int(nws->shape[0], "ws_col.rows");
                int k0 = sz_to_int(nws->shape[1], "ws_col.K");
                if (r0 == rows && k0 == K) {
                    have_col = 1;
                }
            }
        }
    }

    VALUE vcol = Qnil;
    if (want_dw && !have_col) {
        /* Need to allocate col */
        vcol = sfloat_new_2d(rows, K);
    } else if (want_dw && have_col) {
        /* Use col from workspace */
        vcol = ws_col;
    }

    float *col = NULL;
    if (vcol != Qnil) {
        if (have_col) {
            /* We take col from workspace, so we need the read pointer */
            col = (float*)na_data_for_read(vcol);
        } else {
            /* We have to calculate col with im2col */
            col = (float*)na_data_for_write(vcol);
        }
    }

    conv2d_bwd_args args;
    args.x = x; args.w = w; args.dout = dout;
    args.dout2d = dout2d;
    args.dcol = dcol;
    args.dx = dx;
    args.dw = dw;
    args.db = db;
    args.N=N; args.C=C; args.H=H; args.W=W;
    args.Cout=Cout; args.Kh=Kh; args.Kw=Kw;
    args.OH=OH; args.OW=OW;
    args.rows=rows; args.K=K;
    args.stride=stride; args.pad=pad;
    args.want_dx=want_dx; args.want_dw=want_dw; args.want_db=want_db;
    args.col = col;
    args.have_col = have_col;

    args.bad = 0;
    args.bad_where = 0;

    /* Guard temporary and output variables */
    RB_GC_GUARD(vdx);
    RB_GC_GUARD(vdw);
    RB_GC_GUARD(vdb);
    RB_GC_GUARD(vdout2d);
    RB_GC_GUARD(vcol);
    RB_GC_GUARD(vdcol);

    if ((want_dx || want_dw || want_db) && !dout2d) {
        rb_raise(rb_eRuntimeError, "internal: dout2d is NULL but required");
    }
    if (want_dx && (!dx || !dcol)) {
        rb_raise(rb_eRuntimeError, "internal: dx/dcol is NULL but want_dx=1");
    }
    if (want_dw && (!dw || !col)) {
        rb_raise(rb_eRuntimeError, "internal: dw/col is NULL but want_dw=1");
    }
    if (want_db && (!db)) {
        rb_raise(rb_eRuntimeError, "internal: db is NULL but want_db=1");
    }

    /* Run without GVL */
    rb_thread_call_without_gvl(conv2d_backward_nogvl, &args, RUBY_UBF_IO, NULL);

    if (args.bad) {
        const char *where =
            (args.bad_where==1) ? "dout2d" :
            (args.bad_where==2) ? "dw" :
            (args.bad_where==3) ? "dcol" :
            (args.bad_where==4) ? "dx" :
            (args.bad_where==5) ? "db" : "unknown";
        rb_raise(rb_eRuntimeError, "conv2d_backward produced NaN/Inf in %s", where);
    }


    return rb_ary_new_from_args(3, vdx, vdw, vdb);
}


/* ---------- Maurograd::Ext.conv_transpose2d_forward ----------
 *
 * A transposed convolution is the gradient of a convolution with respect
 * to its input: for the convolution that maps [N, Cout, OH, OW] to the
 * shape of x, [N, Cin, H, W], with weight w [Cin, Cout, Kh, Kw], it maps x
 * back to [N, Cout, OH, OW]. So it is conv2d_backward's dx path, with x in
 * the role of dout: dout2d = pack(x), dcol = dout2d w, then col2im scatters
 * dcol into the larger output. That path never reads the convolution's
 * input, so none is needed, only its size (out_h, out_w), which the caller
 * computes as (H - 1) stride - 2 pad + K + output_padding. */
static VALUE mg_conv_transpose2d_forward(VALUE self, VALUE vx, VALUE vw,
                                         VALUE vstride, VALUE vpad,
                                         VALUE vout_h, VALUE vout_w)
{
    if (!rb_obj_is_kind_of(vx, cSFloat_)) rb_raise(rb_eTypeError, "x must be Numo::SFloat");
    if (!rb_obj_is_kind_of(vw, cSFloat_)) rb_raise(rb_eTypeError, "w must be Numo::SFloat");
    check_sfloat_contiguous(vx, "x");
    check_sfloat_contiguous(vw, "w");

    narray_t *nx, *nw;
    GetNArray(vx, nx);
    GetNArray(vw, nw);
    if (nx->ndim != 4) rb_raise(rb_eArgError, "x must be 4D [N,Cin,H,W]");
    if (nw->ndim != 4) rb_raise(rb_eArgError, "w must be 4D [Cin,Cout,Kh,Kw]");

    const int stride = NUM2INT(vstride);
    const int pad    = NUM2INT(vpad);
    const int OH = NUM2INT(vout_h), OW = NUM2INT(vout_w);

    const int N   = sz_to_int(nx->shape[0], "N");
    const int Cin = sz_to_int(nx->shape[1], "Cin");
    const int H   = sz_to_int(nx->shape[2], "H");
    const int W   = sz_to_int(nx->shape[3], "W");
    if (sz_to_int(nw->shape[0], "w.Cin") != Cin)
        rb_raise(rb_eArgError, "channel mismatch: x has %d channels, w expects %d", Cin, (int)nw->shape[0]);
    const int Cout = sz_to_int(nw->shape[1], "Cout");
    const int Kh   = sz_to_int(nw->shape[2], "Kh");
    const int Kw   = sz_to_int(nw->shape[3], "Kw");
    check_window_params(Kh, Kw, stride, pad);
    if (OH <= 0 || OW <= 0 ||
        (OH + 2*pad - Kh) / stride + 1 != H || (OW + 2*pad - Kw) / stride + 1 != W) {
        rb_raise(rb_eArgError, "output size (%d,%d) is not one a stride-%d convolution maps to (%d,%d)",
                 OH, OW, stride, H, W);
    }

    /* In conv2d_backward's terms: the convolution's input is [N, Cout, OH, OW],
     * its output (here, x) [N, Cin, H, W], with Cin output channels. */
    const int rows = N * H * W;
    const int K    = Cout * Kh * Kw;

    VALUE vy = sfloat_new_4d(N, Cout, OH, OW);
    VALUE vdout2d = sfloat_new_2d(rows, Cin);
    VALUE vdcol = sfloat_new_2d(rows, K);
    float *y = (float*)na_data_for_write(vy);
    memset(y, 0, sizeof(float) * (size_t)N * Cout * OH * OW);

    conv2d_bwd_args args;
    memset(&args, 0, sizeof(args));
    args.x = NULL;
    args.w = (const float*)na_data_for_read(vw);
    args.dout = (const float*)na_data_for_read(vx);
    args.dout2d = (float*)na_data_for_write(vdout2d);
    args.dcol = (float*)na_data_for_write(vdcol);
    args.dx = y;
    args.N=N; args.C=Cout; args.H=OH; args.W=OW;
    args.Cout=Cin; args.Kh=Kh; args.Kw=Kw;
    args.OH=H; args.OW=W;
    args.rows=rows; args.K=K;
    args.stride=stride; args.pad=pad;
    args.want_dx=1;

    RB_GC_GUARD(vdout2d);
    RB_GC_GUARD(vdcol);
    rb_thread_call_without_gvl(conv2d_backward_nogvl, &args, RUBY_UBF_IO, NULL);
    if (args.bad) rb_raise(rb_eRuntimeError, "conv_transpose2d_forward produced NaN/Inf");
    return vy;
}


/* ---------- Maurograd::Ext.im2col ---------- */

static VALUE mg_im2col(VALUE self, VALUE vx, VALUE vkh, VALUE vkw, VALUE vstride, VALUE vpad)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);

    int kh = NUM2INT(vkh), kw = NUM2INT(vkw);
    int stride = NUM2INT(vstride), pad = NUM2INT(vpad);
    check_window_params(kh, kw, stride, pad);

    if (nx->ndim != 4) rb_raise(rb_eArgError, "x must be 4D (NCHW)");

    int N = sz_to_int(nx->shape[0], "N");
    int C = sz_to_int(nx->shape[1], "C");
    int H = sz_to_int(nx->shape[2], "H");
    int W = sz_to_int(nx->shape[3], "W");

    int OH = (H + 2*pad - kh) / stride + 1;
    int OW = (W + 2*pad - kw) / stride + 1;
    if (OH <= 0 || OW <= 0) rb_raise(rb_eArgError, "invalid output shape");

    int rows = sz_to_int((size_t)N * (size_t)OH * (size_t)OW, "rows");
    int cols = sz_to_int((size_t)C * (size_t)kh * (size_t)kw, "cols");

    size_t out_shape[2] = { (size_t)rows, (size_t)cols };
    VALUE vout = nary_new(cSFloat_, 2, out_shape);

    float *x   = (float*)na_data_for_read(vx);
    float *out = (float*)na_data_for_write(vout);

    im2col_f32(x, out, N, C, H, W, kh, kw, stride, pad, OH, OW);

    return vout;
}



/* ---------- col2im ---------- */

static VALUE mg_col2im(VALUE self,
                       VALUE vdcol,
                       VALUE vxshape,
                       VALUE vkh,
                       VALUE vkw,
                       VALUE vstride,
                       VALUE vpad)
{
    check_sfloat_contiguous(vdcol, "dcol");

    int Kh = NUM2INT(vkh);
    int Kw = NUM2INT(vkw);
    int stride = NUM2INT(vstride);
    int pad = NUM2INT(vpad);
    check_window_params(Kh, Kw, stride, pad);

    Check_Type(vxshape, T_ARRAY);
    if (RARRAY_LEN(vxshape) != 4) rb_raise(rb_eArgError, "x_shape must be [N, C, H, W]");
    int dims[4];
    for (int i = 0; i < 4; i++) {
        long d = NUM2LONG(rb_ary_entry(vxshape, i));
        if (d <= 0) rb_raise(rb_eArgError, "x_shape entries must be positive");
        dims[i] = sz_to_int((size_t)d, "x_shape entry");
    }
    int N = dims[0], C = dims[1], H = dims[2], W = dims[3];

    int OH = (H + 2*pad - Kh) / stride + 1;
    int OW = (W + 2*pad - Kw) / stride + 1;
    if (OH <= 0 || OW <= 0) rb_raise(rb_eArgError, "invalid output shape");

    /* dcol must be exactly the [N*OH*OW, C*Kh*Kw] matrix im2col would
     * produce for this shape: col2im_f32 reads that many floats from it. */
    size_t rows = (size_t)N * (size_t)OH * (size_t)OW;
    size_t cols = (size_t)C * (size_t)Kh * (size_t)Kw;
    sz_to_int(rows, "rows");
    sz_to_int(cols, "cols");
    narray_t *ndc;
    GetNArray(vdcol, ndc);
    if (ndc->ndim != 2 || ndc->shape[0] != rows || ndc->shape[1] != cols) {
        rb_raise(rb_eArgError, "dcol must have shape [%zu, %zu] for x_shape [%d, %d, %d, %d]",
                 rows, cols, N, C, H, W);
    }

    size_t out_shape[4] = { (size_t)N, (size_t)C, (size_t)H, (size_t)W };
    VALUE vdx = nary_new(cSFloat_, 4, out_shape);

    float *dx   = (float*)na_data_for_write(vdx);
    float *dcol = (float*)na_data_for_read(vdcol);

    col2im_f32(dcol, dx, N, C, H, W, Kh, Kw, stride, pad, OH, OW);

    return vdx;
}



/* ---------- Init ---------- */

/* ---------- Maurograd::Ext.maxpool2d_forward / maxpool2d_backward ---------- */

/*
 * Direct MaxPool2D kernels (NCHW), replacing the im2col + Numo reduction
 * path: no [rows, C*Kh*Kw] window matrix and no float mask are ever built.
 *
 * Forward returns [y, argmax]:
 *   y      SFloat [N,C,OH,OW]  window maxima
 *   argmax Int32  [N,C,OH,OW]  flat index into x of each window's maximum,
 *                              or -1 when the maximum is a padding cell
 *
 * Semantics:
 * - Padding cells count as 0.0 (Maurograd's documented convention; PyTorch
 *   pads with -inf instead).
 * - Ties go to the FIRST maximum in row-major window order, so each output
 *   sends its gradient to exactly one input (as PyTorch does).
 *
 * Backward scatters dout into dx at the recorded argmax positions (windows
 * can overlap when stride < kernel, hence +=).
 */
static VALUE mg_maxpool2d_forward(VALUE self, VALUE vx, VALUE vkh, VALUE vkw, VALUE vstride, VALUE vpad)
{
    if (!rb_obj_is_kind_of(vx, cSFloat_)) rb_raise(rb_eTypeError, "x must be Numo::SFloat");

    narray_t *nx;
    GetNArray(vx, nx);
    if (nx->ndim != 4) rb_raise(rb_eArgError, "x must be 4D (NCHW)");
    if (!RTEST(na_check_contiguous(vx))) rb_raise(rb_eArgError, "x must be contiguous");

    const int kh = NUM2INT(vkh), kw = NUM2INT(vkw);
    const int stride = NUM2INT(vstride), pad = NUM2INT(vpad);
    if (kh <= 0 || kw <= 0 || stride <= 0 || pad < 0) rb_raise(rb_eArgError, "invalid kernel/stride/padding");

    const int N = sz_to_int(nx->shape[0], "N");
    const int C = sz_to_int(nx->shape[1], "C");
    const int H = sz_to_int(nx->shape[2], "H");
    const int W = sz_to_int(nx->shape[3], "W");

    const int OH = (H + 2*pad - kh) / stride + 1;
    const int OW = (W + 2*pad - kw) / stride + 1;
    if (OH <= 0 || OW <= 0) rb_raise(rb_eArgError, "invalid output shape");
    if ((size_t)N * C * H * W > (size_t)INT32_MAX) rb_raise(rb_eArgError, "input too large for int32 argmax");

    size_t oshape[4] = { (size_t)N, (size_t)C, (size_t)OH, (size_t)OW };
    VALUE vy = nary_new(cSFloat_, 4, oshape);
    VALUE vidx = nary_new(cInt32_, 4, oshape);

    const float *x = (const float*)na_data_for_read(vx);
    float *y = (float*)na_data_for_write(vy);
    int32_t *idx = (int32_t*)na_data_for_write(vidx);

    size_t o = 0;
    for (int nc = 0; nc < N * C; nc++) {
        const float *xp = x + (size_t)nc * H * W;
        const int32_t plane = nc * H * W;
        for (int oy = 0; oy < OH; oy++) {
            const int y0 = oy * stride - pad;
            for (int ox = 0; ox < OW; ox++, o++) {
                const int x0 = ox * stride - pad;
                float best = 0.0f;
                int32_t best_i = -1;
                int first = 1;
                for (int ky = 0; ky < kh; ky++) {
                    const int iy = y0 + ky;
                    const int row_in = (unsigned)iy < (unsigned)H;
                    for (int kx = 0; kx < kw; kx++) {
                        const int ix = x0 + kx;
                        const int in = row_in && (unsigned)ix < (unsigned)W;
                        const float v = in ? xp[iy * W + ix] : 0.0f;
                        if (first || v > best) {
                            best = v;
                            best_i = in ? plane + iy * W + ix : -1;
                            first = 0;
                        }
                    }
                }
                y[o] = best;
                idx[o] = best_i;
            }
        }
    }

    RB_GC_GUARD(vx);
    return rb_assoc_new(vy, vidx);
}

static VALUE mg_maxpool2d_backward(VALUE self, VALUE vdout, VALUE vidx, VALUE vinput_shape)
{
    if (!rb_obj_is_kind_of(vdout, cSFloat_)) rb_raise(rb_eTypeError, "dout must be Numo::SFloat");
    if (!rb_obj_is_kind_of(vidx, cInt32_)) rb_raise(rb_eTypeError, "argmax must be Numo::Int32");
    if (!RTEST(na_check_contiguous(vdout))) rb_raise(rb_eArgError, "dout must be contiguous");
    Check_Type(vinput_shape, T_ARRAY);
    if (RARRAY_LEN(vinput_shape) != 4) rb_raise(rb_eArgError, "input_shape must have 4 dims");

    narray_t *nd, *ni;
    GetNArray(vdout, nd);
    GetNArray(vidx, ni);
    if (nd->size != ni->size) rb_raise(rb_eArgError, "dout/argmax size mismatch");

    size_t xshape[4];
    size_t xsize = 1;
    for (int i = 0; i < 4; i++) {
        long d = NUM2LONG(rb_ary_entry(vinput_shape, i));
        if (d <= 0) rb_raise(rb_eArgError, "invalid input_shape");
        xshape[i] = (size_t)d;
        xsize *= (size_t)d;
    }

    VALUE vdx = nary_new(cSFloat_, 4, xshape);
    float *dx = (float*)na_data_for_write(vdx);
    memset(dx, 0, sizeof(float) * xsize);

    const float *dout = (const float*)na_data_for_read(vdout);
    const int32_t *idx = (const int32_t*)na_data_for_read(vidx);

    for (size_t o = 0; o < nd->size; o++) {
        const int32_t i = idx[o];
        if (i >= 0) {
            if ((size_t)i >= xsize) rb_raise(rb_eArgError, "argmax index out of range");
            dx[i] += dout[o];
        }
    }

    RB_GC_GUARD(vdout);
    RB_GC_GUARD(vidx);
    return vdx;
}

/* ---------- Maurograd::Ext.relu_forward / relu_backward ---------- */

static VALUE sfloat_new_like(VALUE v)
{
    narray_t *na;
    GetNArray(v, na);
    return nary_new(cSFloat_, na->ndim, na->shape);
}

/* ---------- Maurograd::Ext.greater ---------- */

/* 1 where a > b (a >= b with or_equal), 0 elsewhere, as Numo::SFloat: the
 * comparisons masks in gradients are made of. Numo's own (a Bit array,
 * then cast) take ~15x longer. a and b have the same number of elements,
 * or one of them has a single one (broadcast); the result has the shape
 * of the larger. Written as arithmetic on the comparison, so that it
 * vectorizes. */
static VALUE mg_greater(VALUE self, VALUE va, VALUE vb, VALUE vor_equal)
{
    check_sfloat_contiguous(va, "a");
    check_sfloat_contiguous(vb, "b");
    narray_t *na, *nb;
    GetNArray(va, na);
    GetNArray(vb, nb);
    size_t n = na->size > nb->size ? na->size : nb->size;
    if (!((na->size == n || na->size == 1) && (nb->size == n || nb->size == 1)))
        rb_raise(rb_eArgError, "greater: a and b must have the same size, or one a single element");

    VALUE vy = sfloat_new_like(na->size == n ? va : vb);
    const float *restrict a = (const float*)na_data_for_read(va);
    const float *restrict b = (const float*)na_data_for_read(vb);
    float *restrict y = (float*)na_data_for_write(vy);
    const int eq = RTEST(vor_equal);
    if (na->size == n && nb->size == n) {
        if (eq) for (size_t i = 0; i < n; i++) y[i] = (float)(a[i] >= b[i]);
        else for (size_t i = 0; i < n; i++) y[i] = (float)(a[i] > b[i]);
    } else if (nb->size == 1) {
        const float s = b[0];
        if (eq) for (size_t i = 0; i < n; i++) y[i] = (float)(a[i] >= s);
        else for (size_t i = 0; i < n; i++) y[i] = (float)(a[i] > s);
    } else {
        const float s = a[0];
        if (eq) for (size_t i = 0; i < n; i++) y[i] = (float)(s >= b[i]);
        else for (size_t i = 0; i < n; i++) y[i] = (float)(s > b[i]);
    }

    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    return vy;
}

/* The sum over every axis but the second (the channels) of an [N, C, ...]
 * array: an SFloat [C], accumulated in double. A bias's gradient, which
 * Numo computes several times slower (a multi-axis sum of a strided view). */
static VALUE mg_channel_sum(VALUE self, VALUE vx)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);
    if (nx->ndim < 2) rb_raise(rb_eArgError, "channel_sum: x must be [N, C, ...]");

    const size_t n = nx->shape[0], c = nx->shape[1];
    const size_t inner = (n * c) == 0 ? 0 : nx->size / (n * c);
    size_t shape[1] = { c };
    VALUE vy = nary_new(cSFloat_, 1, shape);
    const float *restrict x = (const float*)na_data_for_read(vx);
    float *restrict y = (float*)na_data_for_write(vy);

    for (size_t j = 0; j < c; j++) {
        double total = 0.0;
        for (size_t i = 0; i < n; i++) {
            const float *restrict row = x + (i * c + j) * inner;
            /* Eight independent partial sums, so that the loop vectorizes. */
            float part[8] = {0};
            size_t k = 0;
            for (; k + 8 <= inner; k += 8)
                for (int l = 0; l < 8; l++) part[l] += row[k + l];
            for (; k < inner; k++) part[0] += row[k];
            for (int l = 0; l < 8; l++) total += part[l];
        }
        y[j] = (float)total;
    }

    RB_GC_GUARD(vx);
    return vy;
}

/* y = max(x, 0), any shape. */
static VALUE mg_relu_forward(VALUE self, VALUE vx)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);

    VALUE vy = sfloat_new_like(vx);
    const float *restrict x = (const float*)na_data_for_read(vx);
    float *restrict y = (float*)na_data_for_write(vy);
    for (size_t i = 0; i < nx->size; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;

    RB_GC_GUARD(vx);
    return vy;
}

/* dx = dy where y > 0, else 0 (y > 0 exactly where x > 0). */
static VALUE mg_relu_backward(VALUE self, VALUE vdy, VALUE vy)
{
    check_sfloat_contiguous(vdy, "dy");
    check_sfloat_contiguous(vy, "y");
    narray_t *nd, *ny;
    GetNArray(vdy, nd);
    GetNArray(vy, ny);
    if (nd->size != ny->size) rb_raise(rb_eArgError, "dy/y size mismatch");

    VALUE vdx = sfloat_new_like(vdy);
    const float *restrict dy = (const float*)na_data_for_read(vdy);
    const float *restrict y = (const float*)na_data_for_read(vy);
    float *restrict dx = (float*)na_data_for_write(vdx);
    /* Load both operands unconditionally: written as `y > 0 ? dy[i] : 0`,
     * the compiler may not read dy[i] speculatively, so it emits a real
     * branch, which the CPU mispredicts ~50% of the time on activations
     * (~9x slower than this vectorizable select, measured). */
    for (size_t i = 0; i < nd->size; i++) {
        const float g = dy[i];
        dx[i] = y[i] > 0.0f ? g : 0.0f;
    }

    RB_GC_GUARD(vdy);
    RB_GC_GUARD(vy);
    return vdx;
}

/* ---------- Maurograd::Ext.tanh / logistic ---------- */

/* tanh(x) and 1 / (1 + e^-x), elementwise on f32. Numo computes them a
 * scalar libm call per element, and the logistic function as four array
 * operations: ~45 us for 16k elements. With Accelerate, vForce's
 * vectorized functions. For large negative x, e^-x overflows to infinity
 * and the logistic function gives 0, the right limit. */
static VALUE mg_activation(VALUE vx, int logistic)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);

    VALUE vy = sfloat_new_like(vx);
    const float *restrict x = (const float*)na_data_for_read(vx);
    float *restrict y = (float*)na_data_for_write(vy);
    const size_t n = nx->size;
#ifdef MAUROGRAD_USE_ACCELERATE
    /* vForce takes an int count: go in chunks. */
    for (size_t start = 0; start < n; start += INT_MAX) {
        const int len = (int)((n - start) < (size_t)INT_MAX ? (n - start) : (size_t)INT_MAX);
        if (logistic) {
            for (int i = 0; i < len; i++) y[start + i] = -x[start + i];
            vvexpf(y + start, y + start, &len);
            for (int i = 0; i < len; i++) y[start + i] = 1.0f / (1.0f + y[start + i]);
        } else {
            vvtanhf(y + start, x + start, &len);
        }
    }
#else
    if (logistic) for (size_t i = 0; i < n; i++) y[i] = 1.0f / (1.0f + expf(-x[i]));
    else for (size_t i = 0; i < n; i++) y[i] = tanhf(x[i]);
#endif

    RB_GC_GUARD(vx);
    return vy;
}

static VALUE mg_tanh(VALUE self, VALUE vx) { return mg_activation(vx, 0); }
static VALUE mg_logistic(VALUE self, VALUE vx) { return mg_activation(vx, 1); }

/* ---------- Maurograd::Ext.tanh_grad / logistic_grad ---------- */

/* The gradients of tanh and of the logistic function from their result
 * y, for the output gradient g, in one pass: g * (1 - y^2) and
 * g * y * (1 - y). */
static VALUE activation_grad(VALUE vg, VALUE vy, int logistic)
{
    check_sfloat_contiguous(vg, "g");
    check_sfloat_contiguous(vy, "y");
    narray_t *ng, *ny;
    GetNArray(vg, ng);
    GetNArray(vy, ny);
    if (ng->size != ny->size) rb_raise(rb_eArgError, "g/y size mismatch");

    VALUE vdx = sfloat_new_like(vy);
    const float *restrict g = (const float*)na_data_for_read(vg);
    const float *restrict y = (const float*)na_data_for_read(vy);
    float *restrict dx = (float*)na_data_for_write(vdx);
    if (logistic) for (size_t i = 0; i < ny->size; i++) dx[i] = g[i] * (y[i] * (1.0f - y[i]));
    else for (size_t i = 0; i < ny->size; i++) dx[i] = g[i] * (1.0f - y[i] * y[i]);

    RB_GC_GUARD(vg);
    RB_GC_GUARD(vy);
    return vdx;
}

static VALUE mg_tanh_grad(VALUE self, VALUE vg, VALUE vy) { return activation_grad(vg, vy, 0); }
static VALUE mg_logistic_grad(VALUE self, VALUE vg, VALUE vy) { return activation_grad(vg, vy, 1); }

/* ---------- Maurograd::Ext.batchnorm2d_forward / batchnorm2d_backward ---------- */

/* Optional per-channel [C] SFloat (nil allowed); returns NULL for nil. */
static const float* channel_vec_or_null(VALUE v, int C, const char *name)
{
    if (NIL_P(v)) return NULL;
    check_sfloat_contiguous(v, name);
    narray_t *na;
    GetNArray(v, na);
    if ((int)na->size != C) rb_raise(rb_eArgError, "%s must have %d elements", name, C);
    return (const float*)na_data_for_read(v);
}

/*
 * Per-channel batch normalization of x [N,C,H,W].
 *
 * If mean/var are nil (training), the batch statistics are computed here
 * (biased variance, accumulated in double). Otherwise (eval) the given
 * running statistics are used.
 *
 * Returns [y, x_hat, mean, var, inv_std]; the last three are [C] arrays.
 */
static VALUE mg_batchnorm2d_forward(VALUE self, VALUE vx, VALUE vmean, VALUE vvar,
                                    VALUE vgamma, VALUE vbeta, VALUE veps)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);
    if (nx->ndim != 4) rb_raise(rb_eArgError, "x must be 4D (NCHW)");

    const int N = sz_to_int(nx->shape[0], "N");
    const int C = sz_to_int(nx->shape[1], "C");
    const size_t HW = nx->shape[2] * nx->shape[3];
    const double m = (double)N * (double)HW;
    const double eps = NUM2DBL(veps);

    if (NIL_P(vmean) != NIL_P(vvar)) rb_raise(rb_eArgError, "mean and var must both be given or both be nil");
    const float *rmean = channel_vec_or_null(vmean, C, "mean");
    const float *rvar = channel_vec_or_null(vvar, C, "var");
    const float *gamma = channel_vec_or_null(vgamma, C, "gamma");
    const float *beta = channel_vec_or_null(vbeta, C, "beta");

    size_t cshape[1] = { (size_t)C };
    VALUE vy = sfloat_new_like(vx);
    VALUE vxhat = sfloat_new_like(vx);
    VALUE vmean_out = nary_new(cSFloat_, 1, cshape);
    VALUE vvar_out = nary_new(cSFloat_, 1, cshape);
    VALUE vinv_out = nary_new(cSFloat_, 1, cshape);

    const float *x = (const float*)na_data_for_read(vx);
    float *y = (float*)na_data_for_write(vy);
    float *xhat = (float*)na_data_for_write(vxhat);
    float *mean_out = (float*)na_data_for_write(vmean_out);
    float *var_out = (float*)na_data_for_write(vvar_out);
    float *inv_out = (float*)na_data_for_write(vinv_out);

    for (int c = 0; c < C; c++) {
        double mu, var;
        if (rmean) {
            mu = rmean[c];
            var = rvar[c];
        } else {
            double s = 0.0;
            for (int n = 0; n < N; n++) {
                const float *p = x + ((size_t)n * C + c) * HW;
                for (size_t i = 0; i < HW; i++) s += p[i];
            }
            mu = s / m;
            double ss = 0.0;
            for (int n = 0; n < N; n++) {
                const float *p = x + ((size_t)n * C + c) * HW;
                for (size_t i = 0; i < HW; i++) { const double d = p[i] - mu; ss += d * d; }
            }
            var = ss / m;
        }

        const float inv_std = (float)(1.0 / sqrt(var + eps));
        const float g = gamma ? gamma[c] : 1.0f;
        const float b = beta ? beta[c] : 0.0f;
        const float fmu = (float)mu;

        for (int n = 0; n < N; n++) {
            const size_t off = ((size_t)n * C + c) * HW;
            for (size_t i = 0; i < HW; i++) {
                const float xh = (x[off + i] - fmu) * inv_std;
                xhat[off + i] = xh;
                y[off + i] = g * xh + b;
            }
        }

        mean_out[c] = fmu;
        var_out[c] = (float)var;
        inv_out[c] = inv_std;
    }

    RB_GC_GUARD(vx);
    VALUE res = rb_ary_new_capa(5);
    rb_ary_push(res, vy);
    rb_ary_push(res, vxhat);
    rb_ary_push(res, vmean_out);
    rb_ary_push(res, vvar_out);
    rb_ary_push(res, vinv_out);
    return res;
}

/*
 * Backward of the above, given dout [N,C,H,W] and the cached x_hat/inv_std.
 *
 *   dgamma[c] = sum(dout * x_hat)      dbeta[c] = sum(dout)
 *
 * training (batch statistics depend on x), per channel:
 *   dx = gamma * inv_std / m * (m * dout - sum(dout) - x_hat * sum(dout * x_hat))
 * eval (fixed running statistics):
 *   dx = gamma * inv_std * dout
 *
 * Returns [dx, dgamma, dbeta].
 */
static VALUE mg_batchnorm2d_backward(VALUE self, VALUE vdout, VALUE vxhat, VALUE vinv,
                                     VALUE vgamma, VALUE vtraining)
{
    check_sfloat_contiguous(vdout, "dout");
    check_sfloat_contiguous(vxhat, "x_hat");
    narray_t *nd, *nh;
    GetNArray(vdout, nd);
    GetNArray(vxhat, nh);
    if (nd->ndim != 4) rb_raise(rb_eArgError, "dout must be 4D (NCHW)");
    if (nd->size != nh->size) rb_raise(rb_eArgError, "dout/x_hat size mismatch");

    const int N = sz_to_int(nd->shape[0], "N");
    const int C = sz_to_int(nd->shape[1], "C");
    const size_t HW = nd->shape[2] * nd->shape[3];
    const double m = (double)N * (double)HW;
    const int training = RTEST(vtraining);

    const float *inv = channel_vec_or_null(vinv, C, "inv_std");
    if (!inv) rb_raise(rb_eArgError, "inv_std is required");
    const float *gamma = channel_vec_or_null(vgamma, C, "gamma");

    size_t cshape[1] = { (size_t)C };
    VALUE vdx = sfloat_new_like(vdout);
    VALUE vdgamma = nary_new(cSFloat_, 1, cshape);
    VALUE vdbeta = nary_new(cSFloat_, 1, cshape);

    const float *dout = (const float*)na_data_for_read(vdout);
    const float *xhat = (const float*)na_data_for_read(vxhat);
    float *dx = (float*)na_data_for_write(vdx);
    float *dgamma = (float*)na_data_for_write(vdgamma);
    float *dbeta = (float*)na_data_for_write(vdbeta);

    for (int c = 0; c < C; c++) {
        double sum_d = 0.0, sum_dx = 0.0;
        for (int n = 0; n < N; n++) {
            const size_t off = ((size_t)n * C + c) * HW;
            for (size_t i = 0; i < HW; i++) {
                sum_d += dout[off + i];
                sum_dx += (double)dout[off + i] * xhat[off + i];
            }
        }
        dgamma[c] = (float)sum_dx;
        dbeta[c] = (float)sum_d;

        const float g = gamma ? gamma[c] : 1.0f;
        if (training) {
            const float k = (float)(g * inv[c] / m);
            const float fm = (float)m, fsd = (float)sum_d, fsdx = (float)sum_dx;
            for (int n = 0; n < N; n++) {
                const size_t off = ((size_t)n * C + c) * HW;
                for (size_t i = 0; i < HW; i++)
                    dx[off + i] = k * (fm * dout[off + i] - fsd - xhat[off + i] * fsdx);
            }
        } else {
            const float k = g * inv[c];
            for (int n = 0; n < N; n++) {
                const size_t off = ((size_t)n * C + c) * HW;
                for (size_t i = 0; i < HW; i++) dx[off + i] = k * dout[off + i];
            }
        }
    }

    RB_GC_GUARD(vdout);
    RB_GC_GUARD(vxhat);
    return rb_ary_new_from_args(3, vdx, vdgamma, vdbeta);
}

/* ---------- Maurograd::Ext.group_norm_forward / group_norm_backward ---------- */

/*
 * Group normalization of x [N, C, ...] (C split into G groups of Cg = C / G
 * channels). In row-major NCHW memory each (sample, group) pair is one
 * contiguous row of K = Cg * S elements (S the spatial size), normalized by
 * its own mean and biased variance, accumulated in double; then each
 * channel is scaled and shifted:
 *
 *   x_hat = (x - mean) * inv_std,  y = gamma[c] * x_hat + beta[c]
 *
 * gamma and beta are [C] SFloat or nil. Returns [y, x_hat, inv_std], with
 * inv_std [N * G].
 */
static VALUE mg_group_norm_forward(VALUE self, VALUE vx, VALUE vgamma, VALUE vbeta,
                                   VALUE vgroups, VALUE veps)
{
    check_sfloat_contiguous(vx, "x");
    narray_t *nx;
    GetNArray(vx, nx);
    if (nx->ndim < 2) rb_raise(rb_eArgError, "x must be [N, C, ...]");

    const int N = sz_to_int(nx->shape[0], "N");
    const int C = sz_to_int(nx->shape[1], "C");
    const int G = NUM2INT(vgroups);
    if (G <= 0 || C % G != 0) rb_raise(rb_eArgError, "C (%d) must be a multiple of the number of groups (%d)", C, G);
    size_t S = 1;
    for (int d = 2; d < nx->ndim; d++) S *= nx->shape[d];
    const int Cg = C / G;
    const size_t K = (size_t)Cg * S;
    const double eps = NUM2DBL(veps);

    const float *gamma = channel_vec_or_null(vgamma, C, "gamma");
    const float *beta = channel_vec_or_null(vbeta, C, "beta");

    size_t rshape[1] = { (size_t)N * G };
    VALUE vy = sfloat_new_like(vx);
    VALUE vxhat = sfloat_new_like(vx);
    VALUE vinv = nary_new(cSFloat_, 1, rshape);

    const float *x = (const float*)na_data_for_read(vx);
    float *y = (float*)na_data_for_write(vy);
    float *xhat = (float*)na_data_for_write(vxhat);
    float *inv_out = (float*)na_data_for_write(vinv);

    for (size_t r = 0; r < (size_t)N * G; r++) {
        const size_t off = r * K;
        double s = 0.0;
        for (size_t i = 0; i < K; i++) s += x[off + i];
        const double mu = s / (double)K;
        double ss = 0.0;
        for (size_t i = 0; i < K; i++) { const double d = x[off + i] - mu; ss += d * d; }
        const float inv_std = (float)(1.0 / sqrt(ss / (double)K + eps));
        const float fmu = (float)mu;
        inv_out[r] = inv_std;

        const int c0 = (int)(r % G) * Cg;
        for (int j = 0; j < Cg; j++) {
            const float g = gamma ? gamma[c0 + j] : 1.0f;
            const float b = beta ? beta[c0 + j] : 0.0f;
            const size_t o = off + (size_t)j * S;
            for (size_t i = 0; i < S; i++) {
                const float xh = (x[o + i] - fmu) * inv_std;
                xhat[o + i] = xh;
                y[o + i] = g * xh + b;
            }
        }
    }

    RB_GC_GUARD(vx);
    return rb_ary_new_from_args(3, vy, vxhat, vinv);
}

/*
 * Backward of the above, given dout and the cached x_hat and inv_std.
 * Per channel: dgamma = sum(dout * x_hat), dbeta = sum(dout). Per row,
 * with dxhat = dout * gamma[c]:
 *
 *   dx = inv_std / K * (K * dxhat - sum(dxhat) - x_hat * sum(dxhat * x_hat))
 *
 * Returns [dx, dgamma, dbeta] (the last two nil without gamma).
 */
static VALUE mg_group_norm_backward(VALUE self, VALUE vdout, VALUE vxhat, VALUE vinv,
                                    VALUE vgamma, VALUE vgroups)
{
    check_sfloat_contiguous(vdout, "dout");
    check_sfloat_contiguous(vxhat, "x_hat");
    check_sfloat_contiguous(vinv, "inv_std");
    narray_t *nd, *nh, *ni;
    GetNArray(vdout, nd);
    GetNArray(vxhat, nh);
    GetNArray(vinv, ni);
    if (nd->ndim < 2) rb_raise(rb_eArgError, "dout must be [N, C, ...]");
    if (nd->size != nh->size) rb_raise(rb_eArgError, "dout/x_hat size mismatch");

    const int N = sz_to_int(nd->shape[0], "N");
    const int C = sz_to_int(nd->shape[1], "C");
    const int G = NUM2INT(vgroups);
    if (G <= 0 || C % G != 0) rb_raise(rb_eArgError, "C (%d) must be a multiple of the number of groups (%d)", C, G);
    if (ni->size != (size_t)N * G) rb_raise(rb_eArgError, "inv_std must have N * G elements");
    size_t S = 1;
    for (int d = 2; d < nd->ndim; d++) S *= nd->shape[d];
    const int Cg = C / G;
    const size_t K = (size_t)Cg * S;

    const float *gamma = channel_vec_or_null(vgamma, C, "gamma");

    size_t cshape[1] = { (size_t)C };
    VALUE vdx = sfloat_new_like(vdout);
    VALUE vdgamma = gamma ? nary_new(cSFloat_, 1, cshape) : Qnil;
    VALUE vdbeta = gamma ? nary_new(cSFloat_, 1, cshape) : Qnil;

    const float *dout = (const float*)na_data_for_read(vdout);
    const float *xhat = (const float*)na_data_for_read(vxhat);
    const float *inv = (const float*)na_data_for_read(vinv);
    float *dx = (float*)na_data_for_write(vdx);
    double *acc_g = gamma ? (double*)xcalloc((size_t)C, sizeof(double)) : NULL;
    double *acc_b = gamma ? (double*)xcalloc((size_t)C, sizeof(double)) : NULL;

    for (size_t r = 0; r < (size_t)N * G; r++) {
        const size_t off = r * K;
        const int c0 = (int)(r % G) * Cg;
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < Cg; j++) {
            const float g = gamma ? gamma[c0 + j] : 1.0f;
            const size_t o = off + (size_t)j * S;
            double cg = 0.0, cb = 0.0;
            for (size_t i = 0; i < S; i++) {
                const double d = dout[o + i];
                cb += d;
                cg += d * xhat[o + i];
            }
            if (gamma) { acc_g[c0 + j] += cg; acc_b[c0 + j] += cb; }
            s1 += g * cb;
            s2 += g * cg;
        }
        const float k = inv[r] / (float)K;
        const float fK = (float)K, fs1 = (float)s1, fs2 = (float)s2;
        for (int j = 0; j < Cg; j++) {
            const float g = gamma ? gamma[c0 + j] : 1.0f;
            const size_t o = off + (size_t)j * S;
            for (size_t i = 0; i < S; i++)
                dx[o + i] = k * (fK * g * dout[o + i] - fs1 - xhat[o + i] * fs2);
        }
    }

    if (gamma) {
        float *dgamma = (float*)na_data_for_write(vdgamma);
        float *dbeta = (float*)na_data_for_write(vdbeta);
        for (int c = 0; c < C; c++) { dgamma[c] = (float)acc_g[c]; dbeta[c] = (float)acc_b[c]; }
        xfree(acc_g);
        xfree(acc_b);
    }

    RB_GC_GUARD(vdout);
    RB_GC_GUARD(vxhat);
    RB_GC_GUARD(vinv);
    return rb_ary_new_from_args(3, vdx, vdgamma, vdbeta);
}

void Init_maurograd_ext(void)
{
    cNumo   = rb_const_get(rb_cObject, rb_intern("Numo"));
    cNArray_ = rb_const_get(cNumo, rb_intern("NArray"));
    cSFloat_ = rb_const_get(cNumo, rb_intern("SFloat"));
    cInt32_ = rb_const_get(cNumo, rb_intern("Int32"));
    id_zeros = rb_intern("zeros");

    mMaurograd = rb_define_module("Maurograd");
    mExt = rb_define_module_under(mMaurograd, "Ext");

    /* Which BLAS this build links against ("accelerate" or "openblas"). */
    rb_define_const(mExt, "BLAS", rb_str_freeze(rb_str_new_cstr(MAUROGRAD_BLAS_NAME)));

    rb_define_singleton_method(mExt, "conv2d_forward", mg_conv2d_forward, 6);
    rb_define_singleton_method(mExt, "conv2d_backward", mg_conv2d_backward, 9);

    rb_define_singleton_method(mExt, "conv_transpose2d_forward", mg_conv_transpose2d_forward, 6);

    rb_define_singleton_method(mExt, "im2col", mg_im2col, 5);
    rb_define_singleton_method(mExt, "col2im", mg_col2im, 6);

    rb_define_singleton_method(mExt, "maxpool2d_forward", mg_maxpool2d_forward, 5);
    rb_define_singleton_method(mExt, "maxpool2d_backward", mg_maxpool2d_backward, 3);

    rb_define_singleton_method(mExt, "greater", mg_greater, 3);
    rb_define_singleton_method(mExt, "relu_forward", mg_relu_forward, 1);
    rb_define_singleton_method(mExt, "relu_backward", mg_relu_backward, 2);
    rb_define_singleton_method(mExt, "tanh", mg_tanh, 1);
    rb_define_singleton_method(mExt, "logistic", mg_logistic, 1);
    rb_define_singleton_method(mExt, "tanh_grad", mg_tanh_grad, 2);
    rb_define_singleton_method(mExt, "logistic_grad", mg_logistic_grad, 2);
    rb_define_singleton_method(mExt, "channel_sum", mg_channel_sum, 1);

    rb_define_singleton_method(mExt, "batchnorm2d_forward", mg_batchnorm2d_forward, 6);
    rb_define_singleton_method(mExt, "batchnorm2d_backward", mg_batchnorm2d_backward, 5);

    rb_define_singleton_method(mExt, "group_norm_forward", mg_group_norm_forward, 5);
    rb_define_singleton_method(mExt, "group_norm_backward", mg_group_norm_backward, 5);

    id_col = rb_intern("col");
    sym_col = ID2SYM(id_col);
    rb_global_variable(&sym_col); // optional, but good for safety
}

/*
 * vim: set ts=4 sw=4 et ai
 */
