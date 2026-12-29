/* Neural-network kernels, f32 and f64 (nn_impl.h, once per type):
 * convolution through GEMM (with the input's copy for it kept for the
 * weight gradient on request), transposed convolution, max pooling with its
 * argmax, and batch and group normalization with their gradients. Inputs
 * may be views: they are made contiguous first. */
#include "mg_cpu.h"
#include "ruby/thread.h"
#include <math.h>
#include <limits.h>
#include <string.h>
#ifdef MAUROGRAD_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

typedef struct {
    const void *x, *w, *g;
    void *planes, *tmp, *padded, *y;
    int N, C, H, W, Cout, Kh, Kw, stride, pad, OH, OW, rows, K;
    int tile, keep_planes, have_planes; /* see nn_impl.h */
} conv_args;

/* A tile's planes take up to this many bytes, to stay in the cache from
 * the copy to the product; but a tile has at least TILE_COLUMNS output
 * positions, or one image: a product with fewer columns (many channels,
 * small images) is slower than one out of the cache. */
#define TILE_BYTES ((size_t)1 << 20)
#define TILE_COLUMNS 256

/* A convolution's planes are kept for its weight gradient up to this many
 * bytes. More are faster to write again, a tile at a time in the cache:
 * glibc's malloc gets blocks over 32 MB from the kernel each time, and
 * first touching those pages takes longer than the copy. */
#define KEPT_BYTES ((size_t)32 << 20)

#define T float
#define SFX f32
#define GEMM cblas_sgemm
#include "nn_impl.h"
#undef T
#undef SFX
#undef GEMM

#define T double
#define SFX f64
#define GEMM cblas_dgemm
#include "nn_impl.h"
#undef T
#undef SFX
#undef GEMM

/* ---------- argument checks ---------- */

static mg_array *float_operand(VALUE *v, const char *name, int ndim_min, int ndim_max)
{
    mg_array *a = mg_get(*v);
    if (!mg_is_float(a->dtype)) rb_raise(rb_eArgError, "%s must be f32 or f64, got i32", name);
    if (a->ndim < ndim_min || a->ndim > ndim_max) rb_raise(rb_eArgError, "%s has %d dimensions", name, a->ndim);
    *v = mg_contiguous_copy(*v);
    return mg_get(*v);
}

static void same_dtype(const mg_array *a, const mg_array *b, const char *what)
{
    if (a->dtype != b->dtype) rb_raise(rb_eArgError, "%s: dtypes differ", what);
}

static int to_int(ssize_t v, const char *name)
{
    if (v > INT_MAX) rb_raise(rb_eArgError, "%s too large", name);
    return (int)v;
}

static void window_check(int kh, int kw, int stride, int pad)
{
    if (kh <= 0 || kw <= 0) rb_raise(rb_eArgError, "kernel size must be positive, got %dx%d", kh, kw);
    if (stride <= 0) rb_raise(rb_eArgError, "stride must be positive, got %d", stride);
    if (pad < 0) rb_raise(rb_eArgError, "padding must be >= 0, got %d", pad);
}

static void pair(VALUE ary, const char *name, int *a, int *b)
{
    Check_Type(ary, T_ARRAY);
    if (RARRAY_LEN(ary) != 2) rb_raise(rb_eArgError, "%s must be [h, w]", name);
    *a = NUM2INT(rb_ary_entry(ary, 0));
    *b = NUM2INT(rb_ary_entry(ary, 1));
}

static int out_size(int in, int k, int stride, int pad)
{
    int o = (in + 2 * pad - k) / stride + 1;
    if (in + 2 * pad - k < 0 || o <= 0) rb_raise(rb_eArgError, "the window (%d) is larger than the padded input (%d)", k, in + 2 * pad);
    return o;
}

typedef void (*conv_fn)(const conv_args *);

typedef struct { conv_fn fn; conv_args *args; } conv_call;

static void *run_conv(void *p)
{
    conv_call *c = p;
    mg_signals old;
    mg_block_timer_signals(&old);
    c->fn(c->args);
    mg_restore_signals(&old);
    return NULL;
}

static void call_without_gvl(conv_fn fn, conv_args *a)
{
    conv_call c = { fn, a };
    rb_thread_call_without_gvl(run_conv, &c, RUBY_UBF_IO, NULL);
}

/* The convolution of x [N, C, H, W] with w [Cout, C, Kh, Kw]: sets a and
 * returns the shapes. */
static void conv_setup(conv_args *a, mg_array *x, mg_array *w, int stride, int pad)
{
    memset(a, 0, sizeof(*a));
    if (w->shape[1] != x->shape[1]) rb_raise(rb_eArgError, "conv2d: x has %ld channels, w expects %ld", (long)x->shape[1], (long)w->shape[1]);
    a->N = to_int(x->shape[0], "N");
    a->C = to_int(x->shape[1], "C");
    a->H = to_int(x->shape[2], "H");
    a->W = to_int(x->shape[3], "W");
    a->Cout = to_int(w->shape[0], "Cout");
    a->Kh = to_int(w->shape[2], "Kh");
    a->Kw = to_int(w->shape[3], "Kw");
    a->stride = stride;
    a->pad = pad;
    window_check(a->Kh, a->Kw, stride, pad);
    a->OH = out_size(a->H, a->Kh, stride, pad);
    a->OW = out_size(a->W, a->Kw, stride, pad);
    a->rows = to_int((ssize_t)a->N * a->OH * a->OW, "N * OH * OW");
    a->K = to_int((ssize_t)a->C * a->Kh * a->Kw, "C * Kh * Kw");
}

/* ---------- convolution ---------- */

/* Sets a's tile and allocates its scratch arrays: the planes, of every
 * tile if they are to be kept; the product's (tmp), unless tiles are of
 * one image; and a padded image, if there is padding. Returns the planes,
 * and in others[2] what else must live as long as a. The planes depend on x's shape and the window only, so
 * a convolution and its weight gradient agree on them. */
static VALUE conv_scratch(conv_args *a, mg_dtype dtype, volatile VALUE *others)
{
    const size_t P = (size_t)a->OH * a->OW, image = (size_t)a->K * P * mg_itemsize(dtype);
    size_t tile = image ? TILE_BYTES / image : (size_t)a->N;
    if (P && tile * P < TILE_COLUMNS) tile = (TILE_COLUMNS + P - 1) / P;
    a->tile = tile < 1 || a->N < 1 ? 1 : tile > (size_t)a->N ? a->N : (int)tile;
    others[0] = others[1] = Qnil;
    if (a->tile > 1) {
        ssize_t shape[2] = { a->Cout, (ssize_t)(a->tile * P) };
        others[0] = mg_new(dtype, 2, shape);
        a->tmp = mg_data(mg_get(others[0]));
    }
    if (a->have_planes) return Qnil;
    if (a->pad > 0) {
        ssize_t shape[3] = { a->C, a->H + 2 * (ssize_t)a->pad, a->W + 2 * (ssize_t)a->pad };
        others[1] = mg_new(dtype, 3, shape);
        a->padded = mg_data(mg_get(others[1]));
    }
    ssize_t shape[2] = { a->K, a->keep_planes ? a->rows : (ssize_t)(a->tile * P) };
    VALUE vplanes = mg_new(dtype, 2, shape);
    a->planes = mg_data(mg_get(vplanes));
    return vplanes;
}

/* Whether there is nothing to multiply (BLAS refuses empty matrices). */
static int conv_empty(const conv_args *a) { return a->rows == 0 || a->K == 0 || a->Cout == 0; }

static VALUE conv2d(VALUE vx, VALUE vw, VALUE vstride, VALUE vpad, int saving)
{
    mg_array *x = float_operand(&vx, "x", 4, 4), *w = float_operand(&vw, "w", 4, 4);
    same_dtype(x, w, "conv2d");
    conv_args a;
    conv_setup(&a, x, w, NUM2INT(vstride), NUM2INT(vpad));
    ssize_t y_shape[4] = { a.N, a.Cout, a.OH, a.OW };
    if (conv_empty(&a)) {
        VALUE zeros = mg_new_zeroed(x->dtype, 4, y_shape);
        return saving ? rb_assoc_new(zeros, Qnil) : zeros;
    }
    a.keep_planes = saving && (size_t)a.rows * a.K * mg_itemsize(x->dtype) <= KEPT_BYTES;
    volatile VALUE others[2];
    VALUE vplanes = conv_scratch(&a, x->dtype, others), vy = mg_new(x->dtype, 4, y_shape);
    a.x = mg_data(x);
    a.w = mg_data(w);
    a.y = mg_data(mg_get(vy));
    call_without_gvl(x->dtype == MG_F32 ? conv2d_f32 : conv2d_f64, &a);
    RB_GC_GUARD(vx);
    RB_GC_GUARD(vw);
    RB_GC_GUARD(others[0]);
    RB_GC_GUARD(others[1]);
    RB_GC_GUARD(vplanes);
    return saving ? rb_assoc_new(vy, a.keep_planes ? vplanes : Qnil) : vy;
}

/* CPU.conv2d(x, w, stride, padding): [N, Cout, OH, OW]. */
static VALUE cpu_conv2d(VALUE mod, VALUE x, VALUE w, VALUE stride, VALUE pad) { return conv2d(x, w, stride, pad, 0); }

/* CPU.conv2d_saving(x, w, stride, padding): [y, planes], x's planes [C *
 * Kh * Kw, N * OH * OW], tile after tile, for conv2d_weight_grad; nil if
 * they are too large to be worth keeping. */
static VALUE cpu_conv2d_saving(VALUE mod, VALUE x, VALUE w, VALUE stride, VALUE pad) { return conv2d(x, w, stride, pad, 1); }

/* CPU.conv2d_weight_grad(x, g, kernel, stride, padding, planes): the
 * gradient [Cout, C, Kh, Kw] of a convolution's weight, given x and the
 * output gradient g [N, Cout, OH, OW]; planes: x's from conv2d_saving, or
 * nil to compute them. */
static VALUE cpu_conv2d_weight_grad(VALUE mod, VALUE vx, VALUE vg, VALUE vkernel, VALUE vstride, VALUE vpad, VALUE vplanes)
{
    mg_array *x = float_operand(&vx, "x", 4, 4), *g = float_operand(&vg, "g", 4, 4);
    same_dtype(x, g, "conv2d_weight_grad");
    int kh, kw;
    pair(vkernel, "kernel", &kh, &kw);
    /* A stand-in weight of the right shape for conv_setup. */
    mg_array w = { 0 };
    w.ndim = 4;
    w.shape[0] = g->shape[1];
    w.shape[1] = x->shape[1];
    w.shape[2] = kh;
    w.shape[3] = kw;
    conv_args a;
    conv_setup(&a, x, &w, NUM2INT(vstride), NUM2INT(vpad));
    if (g->shape[0] != a.N || g->shape[2] != a.OH || g->shape[3] != a.OW)
        rb_raise(rb_eArgError, "conv2d_weight_grad: g's shape doesn't match the convolution's output");
    ssize_t dw_shape[4] = { a.Cout, a.C, kh, kw };
    if (!NIL_P(vplanes)) {
        mg_array *planes = float_operand(&vplanes, "planes", 2, 2);
        same_dtype(x, planes, "conv2d_weight_grad");
        if (planes->shape[0] != a.K || planes->shape[1] != a.rows) rb_raise(rb_eArgError, "conv2d_weight_grad: planes has the wrong shape");
        a.planes = mg_data(planes);
        a.keep_planes = a.have_planes = 1;
    }
    if (conv_empty(&a)) return mg_new_zeroed(x->dtype, 4, dw_shape);
    volatile VALUE others[2];
    VALUE vscratch = conv_scratch(&a, x->dtype, others), vdw = mg_new(x->dtype, 4, dw_shape);
    a.x = mg_data(x);
    a.g = mg_data(g);
    a.y = mg_data(mg_get(vdw));
    call_without_gvl(x->dtype == MG_F32 ? conv2d_weight_grad_f32 : conv2d_weight_grad_f64, &a);
    RB_GC_GUARD(vx);
    RB_GC_GUARD(vg);
    RB_GC_GUARD(vplanes);
    RB_GC_GUARD(vscratch);
    RB_GC_GUARD(others[0]);
    RB_GC_GUARD(others[1]);
    return vdw;
}

/* CPU.conv_transpose2d(x, w, stride, padding, output_padding): x [N, Cin,
 * H, W], w [Cin, Cout, Kh, Kw]; [N, Cout, OH, OW] with OH = (H - 1) stride
 * - 2 padding + Kh + output_padding[0] (likewise OW). */
static VALUE cpu_conv_transpose2d(VALUE mod, VALUE vx, VALUE vw, VALUE vstride, VALUE vpad, VALUE voutpad)
{
    mg_array *x = float_operand(&vx, "x", 4, 4), *w = float_operand(&vw, "w", 4, 4);
    same_dtype(x, w, "conv_transpose2d");
    if (w->shape[0] != x->shape[1]) rb_raise(rb_eArgError, "conv_transpose2d: x has %ld channels, w expects %ld", (long)x->shape[1], (long)w->shape[0]);
    int oph, opw;
    pair(voutpad, "output_padding", &oph, &opw);
    const int stride = NUM2INT(vstride), pad = NUM2INT(vpad);
    const int Kh = to_int(w->shape[2], "Kh"), Kw = to_int(w->shape[3], "Kw");
    window_check(Kh, Kw, stride, pad);
    const int H = to_int(x->shape[2], "H"), W = to_int(x->shape[3], "W");
    const int OH = (H - 1) * stride - 2 * pad + Kh + oph, OW = (W - 1) * stride - 2 * pad + Kw + opw;
    if (oph < 0 || opw < 0 || oph >= stride || opw >= stride) rb_raise(rb_eArgError, "output_padding must be in 0...stride");
    if (OH <= 0 || OW <= 0) rb_raise(rb_eArgError, "conv_transpose2d: empty output");

    /* The convolution whose input gradient this is: input [N, Cout, OH,
     * OW], output [N, Cin, H, W]. */
    conv_args a;
    memset(&a, 0, sizeof(a));
    a.N = to_int(x->shape[0], "N");
    a.C = to_int(w->shape[1], "Cout");
    a.H = OH;
    a.W = OW;
    a.Cout = to_int(x->shape[1], "Cin");
    a.Kh = Kh;
    a.Kw = Kw;
    a.stride = stride;
    a.pad = pad;
    a.OH = H;
    a.OW = W;
    a.rows = to_int((ssize_t)a.N * H * W, "N * H * W");
    a.K = to_int((ssize_t)a.C * Kh * Kw, "Cout * Kh * Kw");
    ssize_t y_shape[4] = { a.N, a.C, OH, OW };
    if (conv_empty(&a)) return mg_new_zeroed(x->dtype, 4, y_shape);
    volatile VALUE others[2];
    VALUE vplanes = conv_scratch(&a, x->dtype, others), vy = mg_new(x->dtype, 4, y_shape);
    a.g = mg_data(x);
    a.w = mg_data(w);
    a.y = mg_data(mg_get(vy));
    call_without_gvl(x->dtype == MG_F32 ? conv_transpose2d_f32 : conv_transpose2d_f64, &a);
    RB_GC_GUARD(vx);
    RB_GC_GUARD(vw);
    RB_GC_GUARD(others[0]);
    RB_GC_GUARD(others[1]);
    RB_GC_GUARD(vplanes);
    return vy;
}

/* CPU.im2col(x, kernel, stride, padding): each receptive field of x [N,
 * C, H, W] as a row, [N * OH * OW, C * Kh * Kw] (zeros for padding). */
static VALUE cpu_im2col(VALUE mod, VALUE vx, VALUE vkernel, VALUE vstride, VALUE vpad)
{
    mg_array *x = float_operand(&vx, "x", 4, 4);
    int kh, kw;
    pair(vkernel, "kernel", &kh, &kw);
    mg_array w = { 0 };
    w.ndim = 4;
    w.shape[0] = 1;
    w.shape[1] = x->shape[1];
    w.shape[2] = kh;
    w.shape[3] = kw;
    conv_args a;
    conv_setup(&a, x, &w, NUM2INT(vstride), NUM2INT(vpad));
    ssize_t shape[2] = { a.rows, a.K };
    VALUE vcol = mg_new(x->dtype, 2, shape);
    if (x->dtype == MG_F32) im2col_f32(mg_data(x), mg_data(mg_get(vcol)), a.N, a.C, a.H, a.W, kh, kw, a.stride, a.pad, a.OH, a.OW);
    else im2col_f64(mg_data(x), mg_data(mg_get(vcol)), a.N, a.C, a.H, a.W, kh, kw, a.stride, a.pad, a.OH, a.OW);
    RB_GC_GUARD(vx);
    return vcol;
}

/* CPU.col2im(col, x_shape, kernel, stride, padding): the adjoint of
 * im2col, each row added back into its receptive field of an array of
 * x_shape [N, C, H, W]. */
static VALUE cpu_col2im(VALUE mod, VALUE vcol, VALUE vshape, VALUE vkernel, VALUE vstride, VALUE vpad)
{
    mg_array *col = float_operand(&vcol, "col", 2, 2);
    int kh, kw;
    pair(vkernel, "kernel", &kh, &kw);
    ssize_t shape[MG_MAXDIM];
    if (mg_parse_shape(vshape, shape) != 4) rb_raise(rb_eArgError, "x_shape must be [N, C, H, W]");
    for (int i = 0; i < 4; i++) if (shape[i] <= 0) rb_raise(rb_eArgError, "x_shape entries must be positive");
    mg_array x = { 0 };
    x.ndim = 4;
    memcpy(x.shape, shape, sizeof(ssize_t) * 4);
    mg_array w = { 0 };
    w.ndim = 4;
    w.shape[0] = 1;
    w.shape[1] = shape[1];
    w.shape[2] = kh;
    w.shape[3] = kw;
    conv_args a;
    conv_setup(&a, &x, &w, NUM2INT(vstride), NUM2INT(vpad));
    if (col->shape[0] != a.rows || col->shape[1] != a.K)
        rb_raise(rb_eArgError, "col must have shape [%d, %d] for this x_shape and window", a.rows, a.K);
    VALUE vdx = mg_new_zeroed(col->dtype, 4, shape);
    if (col->dtype == MG_F32) col2im_f32(mg_data(col), mg_data(mg_get(vdx)), a.N, a.C, a.H, a.W, kh, kw, a.stride, a.pad, a.OH, a.OW);
    else col2im_f64(mg_data(col), mg_data(mg_get(vdx)), a.N, a.C, a.H, a.W, kh, kw, a.stride, a.pad, a.OH, a.OW);
    RB_GC_GUARD(vcol);
    return vdx;
}

/* ---------- pooling ---------- */

/* CPU.maxpool2d(x, kernel, stride, padding): [y, argmax], argmax i32 of
 * y's shape (flat indices into x; -1 for a padding cell). */
static VALUE cpu_maxpool2d(VALUE mod, VALUE vx, VALUE vkernel, VALUE vstride, VALUE vpad)
{
    mg_array *x = float_operand(&vx, "x", 4, 4);
    int kh, kw;
    pair(vkernel, "kernel", &kh, &kw);
    const int stride = NUM2INT(vstride), pad = NUM2INT(vpad);
    window_check(kh, kw, stride, pad);
    if (x->size > (size_t)INT32_MAX) rb_raise(rb_eArgError, "maxpool2d: input too large for i32 indices");
    const int N = (int)x->shape[0], C = (int)x->shape[1], H = (int)x->shape[2], W = (int)x->shape[3];
    const int OH = out_size(H, kh, stride, pad), OW = out_size(W, kw, stride, pad);
    ssize_t shape[4] = { N, C, OH, OW };
    VALUE vy = mg_new(x->dtype, 4, shape), vidx = mg_new(MG_I32, 4, shape);
    if (x->dtype == MG_F32) maxpool2d_f32(mg_data(x), mg_data(mg_get(vy)), mg_data(mg_get(vidx)), N, C, H, W, kh, kw, stride, pad, OH, OW);
    else maxpool2d_f64(mg_data(x), mg_data(mg_get(vy)), mg_data(mg_get(vidx)), N, C, H, W, kh, kw, stride, pad, OH, OW);
    RB_GC_GUARD(vx);
    return rb_assoc_new(vy, vidx);
}

/* CPU.maxpool2d_grad(g, argmax, x_shape): dx, g added at each argmax. */
static VALUE cpu_maxpool2d_grad(VALUE mod, VALUE vg, VALUE vidx, VALUE vshape)
{
    mg_array *g = float_operand(&vg, "g", 4, 4);
    vidx = mg_contiguous_copy(vidx);
    mg_array *idx = mg_get(vidx);
    if (idx->dtype != MG_I32 || idx->size != g->size) rb_raise(rb_eArgError, "maxpool2d_grad: argmax must be i32 of g's size");
    ssize_t shape[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    VALUE vdx = mg_new_zeroed(g->dtype, ndim, shape);
    mg_array *dx = mg_get(vdx);
    const int32_t *ip = mg_data(idx);
    for (size_t o = 0; o < idx->size; o++)
        if (ip[o] >= (int32_t)dx->size) rb_raise(rb_eArgError, "maxpool2d_grad: argmax index %d out of range", ip[o]);
    if (g->dtype == MG_F32) maxpool2d_grad_f32(mg_data(g), ip, g->size, mg_data(dx));
    else maxpool2d_grad_f64(mg_data(g), ip, g->size, mg_data(dx));
    RB_GC_GUARD(vg);
    RB_GC_GUARD(vidx);
    return vdx;
}

/* ---------- normalization ---------- */

static size_t spatial(const mg_array *x)
{
    size_t s = 1;
    for (int i = 2; i < x->ndim; i++) s *= (size_t)x->shape[i];
    return s;
}

static mg_array *channel_vector(VALUE *v, const char *name, const mg_array *x, ssize_t n)
{
    mg_array *a = float_operand(v, name, 1, 1);
    same_dtype(x, a, name);
    if (a->shape[0] != n) rb_raise(rb_eArgError, "%s must have %ld elements, got %ld", name, (long)n, (long)a->shape[0]);
    return a;
}

static int groups_arg(VALUE vgroups, const mg_array *x)
{
    int G = NUM2INT(vgroups);
    if (G <= 0 || x->shape[1] % G != 0) rb_raise(rb_eArgError, "C (%ld) must be a multiple of the number of groups (%d)", (long)x->shape[1], G);
    return G;
}

/* Normalization forward: [y, x_hat, inv_std], and for batch norm (groups
 * 0) the channels' mean and unbiased variance. */
static VALUE norm(VALUE vx, VALUE vgamma, VALUE vbeta, VALUE vgroups, VALUE veps, int group)
{
    mg_array *x = float_operand(&vx, "x", 2, MG_MAXDIM);
    const int N = to_int(x->shape[0], "N"), C = to_int(x->shape[1], "C");
    const int G = group ? groups_arg(vgroups, x) : 0;
    mg_array *gamma = channel_vector(&vgamma, "gamma", x, C);
    mg_array *beta = NIL_P(vbeta) ? NULL : channel_vector(&vbeta, "beta", x, C);
    ssize_t inv_shape[1] = { group ? (ssize_t)N * G : C };
    VALUE vy = mg_new(x->dtype, x->ndim, x->shape), vxhat = mg_new(x->dtype, x->ndim, x->shape), vinv = mg_new(x->dtype, 1, inv_shape);
    void *y = mg_data(mg_get(vy)), *xhat = mg_data(mg_get(vxhat)), *inv = mg_data(mg_get(vinv));
    VALUE vmean = group ? Qnil : mg_new(x->dtype, 1, inv_shape), vvar = group ? Qnil : mg_new(x->dtype, 1, inv_shape);
    void *mean = group ? NULL : mg_data(mg_get(vmean)), *var = group ? NULL : mg_data(mg_get(vvar));
    const double eps = NUM2DBL(veps);
    const size_t S = spatial(x);
    if (x->dtype == MG_F32) {
        if (group) group_norm_f32(mg_data(x), mg_data(gamma), beta ? mg_data(beta) : NULL, eps, y, xhat, inv, N, C, G, S);
        else batchnorm_f32(mg_data(x), mg_data(gamma), beta ? mg_data(beta) : NULL, eps, y, xhat, inv, mean, var, N, C, S);
    } else {
        if (group) group_norm_f64(mg_data(x), mg_data(gamma), beta ? mg_data(beta) : NULL, eps, y, xhat, inv, N, C, G, S);
        else batchnorm_f64(mg_data(x), mg_data(gamma), beta ? mg_data(beta) : NULL, eps, y, xhat, inv, mean, var, N, C, S);
    }
    RB_GC_GUARD(vx);
    RB_GC_GUARD(vgamma);
    RB_GC_GUARD(vbeta);
    VALUE res = rb_ary_new_capa(5);
    rb_ary_push(res, vy);
    rb_ary_push(res, vxhat);
    rb_ary_push(res, vinv);
    if (!group) {
        rb_ary_push(res, vmean);
        rb_ary_push(res, vvar);
    }
    return res;
}

/* Normalization gradient: [dx, dgamma, dbeta]. */
static VALUE norm_grad(VALUE vg, VALUE vxhat, VALUE vinv, VALUE vgamma, VALUE vgroups, int group)
{
    mg_array *g = float_operand(&vg, "g", 2, MG_MAXDIM), *xhat = float_operand(&vxhat, "x_hat", 2, MG_MAXDIM);
    same_dtype(g, xhat, "x_hat");
    if (g->ndim != xhat->ndim) rb_raise(rb_eArgError, "g and x_hat differ in shape");
    for (int i = 0; i < g->ndim; i++) if (g->shape[i] != xhat->shape[i]) rb_raise(rb_eArgError, "g and x_hat differ in shape");
    const int N = to_int(g->shape[0], "N"), C = to_int(g->shape[1], "C");
    const int G = group ? groups_arg(vgroups, g) : 0;
    mg_array *inv = channel_vector(&vinv, "inv_std", g, group ? (ssize_t)N * G : C);
    mg_array *gamma = channel_vector(&vgamma, "gamma", g, C);
    ssize_t c_shape[1] = { C };
    VALUE vdx = mg_new(g->dtype, g->ndim, g->shape), vdgamma = mg_new(g->dtype, 1, c_shape), vdbeta = mg_new(g->dtype, 1, c_shape);
    void *dx = mg_data(mg_get(vdx)), *dgamma = mg_data(mg_get(vdgamma)), *dbeta = mg_data(mg_get(vdbeta));
    const size_t S = spatial(g);
    if (g->dtype == MG_F32) {
        if (group) group_norm_grad_f32(mg_data(g), mg_data(xhat), mg_data(inv), mg_data(gamma), dx, dgamma, dbeta, N, C, G, S);
        else batchnorm_grad_f32(mg_data(g), mg_data(xhat), mg_data(inv), mg_data(gamma), dx, dgamma, dbeta, N, C, S);
    } else {
        if (group) group_norm_grad_f64(mg_data(g), mg_data(xhat), mg_data(inv), mg_data(gamma), dx, dgamma, dbeta, N, C, G, S);
        else batchnorm_grad_f64(mg_data(g), mg_data(xhat), mg_data(inv), mg_data(gamma), dx, dgamma, dbeta, N, C, S);
    }
    RB_GC_GUARD(vg);
    RB_GC_GUARD(vxhat);
    RB_GC_GUARD(vinv);
    RB_GC_GUARD(vgamma);
    VALUE res = rb_ary_new_capa(3);
    rb_ary_push(res, vdx);
    rb_ary_push(res, vdgamma);
    rb_ary_push(res, vdbeta);
    return res;
}

/* CPU.batchnorm2d(x, gamma, beta, eps): x [N, C, ...] normalized per
 * channel with the batch's statistics; beta may be nil. [y, x_hat,
 * inv_std, mean, var], the last two as batchnorm2d_statistics gives. */
static VALUE cpu_batchnorm2d(VALUE mod, VALUE x, VALUE gamma, VALUE beta, VALUE eps) { return norm(x, gamma, beta, Qnil, eps, 0); }

/* CPU.batchnorm2d_statistics(x): the channels' [mean, var] of x
 * [N, C, ...], the variance unbiased. */
static VALUE cpu_batchnorm2d_statistics(VALUE mod, VALUE vx)
{
    mg_array *x = float_operand(&vx, "x", 2, MG_MAXDIM);
    const int N = to_int(x->shape[0], "N"), C = to_int(x->shape[1], "C");
    ssize_t c_shape[1] = { C };
    VALUE vmean = mg_new(x->dtype, 1, c_shape), vvar = mg_new(x->dtype, 1, c_shape);
    void *mean = mg_data(mg_get(vmean)), *var = mg_data(mg_get(vvar));
    if (x->dtype == MG_F32) batchnorm_statistics_f32(mg_data(x), mean, var, N, C, spatial(x));
    else batchnorm_statistics_f64(mg_data(x), mean, var, N, C, spatial(x));
    RB_GC_GUARD(vx);
    return rb_assoc_new(vmean, vvar);
}

/* CPU.batchnorm2d_grad(g, x_hat, inv_std, gamma): [dx, dgamma, dbeta]. */
static VALUE cpu_batchnorm2d_grad(VALUE mod, VALUE g, VALUE xhat, VALUE inv, VALUE gamma) { return norm_grad(g, xhat, inv, gamma, Qnil, 0); }

/* CPU.group_norm(x, gamma, beta, groups, eps): [y, x_hat, inv_std], with
 * inv_std [N * groups]. */
static VALUE cpu_group_norm(VALUE mod, VALUE x, VALUE gamma, VALUE beta, VALUE groups, VALUE eps) { return norm(x, gamma, beta, groups, eps, 1); }

/* CPU.group_norm_grad(g, x_hat, inv_std, gamma, groups): [dx, dgamma,
 * dbeta]. */
static VALUE cpu_group_norm_grad(VALUE mod, VALUE g, VALUE xhat, VALUE inv, VALUE gamma, VALUE groups) { return norm_grad(g, xhat, inv, gamma, groups, 1); }

void mg_init_nn(void)
{
    rb_define_module_function(mg_mCPU, "conv2d", cpu_conv2d, 4);
    rb_define_module_function(mg_mCPU, "conv2d_saving", cpu_conv2d_saving, 4);
    rb_define_module_function(mg_mCPU, "conv2d_weight_grad", cpu_conv2d_weight_grad, 6);
    rb_define_module_function(mg_mCPU, "conv_transpose2d", cpu_conv_transpose2d, 5);
    rb_define_module_function(mg_mCPU, "im2col", cpu_im2col, 4);
    rb_define_module_function(mg_mCPU, "col2im", cpu_col2im, 5);
    rb_define_module_function(mg_mCPU, "maxpool2d", cpu_maxpool2d, 4);
    rb_define_module_function(mg_mCPU, "maxpool2d_grad", cpu_maxpool2d_grad, 3);
    rb_define_module_function(mg_mCPU, "batchnorm2d", cpu_batchnorm2d, 4);
    rb_define_module_function(mg_mCPU, "batchnorm2d_statistics", cpu_batchnorm2d_statistics, 1);
    rb_define_module_function(mg_mCPU, "batchnorm2d_grad", cpu_batchnorm2d_grad, 4);
    rb_define_module_function(mg_mCPU, "group_norm", cpu_group_norm, 5);
    rb_define_module_function(mg_mCPU, "group_norm_grad", cpu_group_norm_grad, 5);
}
