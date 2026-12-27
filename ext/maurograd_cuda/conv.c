/* Convolutions, through cuDNN, where the extension is built with it: the
 * forward one, and its gradients with respect to the image (which is what a
 * transposed convolution computes) and to the weight.
 *
 * This is cuDNN's older API, one function per direction, which cuDNN 9
 * still has but deprecates for its graph API. */
#include "mg_cuda.h"

#ifdef HAVE_CUDNN_H
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <cudnn.h>
#include <limits.h>
#include <string.h>

typedef enum { FORWARD, IMAGE_GRAD, WEIGHT_GRAD } direction;

/* A convolution of images [N, C, H, W] with weights [Cout, C, Kh, Kw] to
 * outputs [N, Cout, OH, OW], whichever of the three is computed. */
typedef struct {
    int direction, dtype, N, C, H, W, Cout, Kh, Kw, OH, OW, stride, pad;
} conv_key;

/* cuDNN's descriptors of a convolution, and the algorithm it chose. */
typedef struct plan {
    conv_key key;
    cudnnTensorDescriptor_t image, output;
    cudnnFilterDescriptor_t weight;
    cudnnConvolutionDescriptor_t conv;
    int algo; /* of the direction's own enum */
    size_t workspace;
    struct plan *next;
} plan;

/* Plans are kept, by shape: a network uses the same few at every step. All
 * are dropped at MAXPLANS, for programs whose shapes keep changing. */
#define BUCKETS 256
#define MAXPLANS 1024
#define MAXALGO 32
static plan *plans[BUCKETS];
static int nplans;

static cudnnHandle_t handle;

static void check(cudnnStatus_t status, const char *what)
{
    if (status != CUDNN_STATUS_SUCCESS) rb_raise(mgc_eError, "%s: cuDNN: %s", what, cudnnGetErrorString(status));
}

static void enter(void)
{
    mgc_enter();
    if (handle) return;
    cudnnHandle_t h;
    check(cudnnCreate(&h), "starting cuDNN");
    cudnnStatus_t status = cudnnSetStream(h, mgc_stream());
    if (status != CUDNN_STATUS_SUCCESS) cudnnDestroy(h);
    check(status, "starting cuDNN");
    handle = h;
}

static void plan_free(plan *p)
{
    if (p->image) cudnnDestroyTensorDescriptor(p->image);
    if (p->output) cudnnDestroyTensorDescriptor(p->output);
    if (p->weight) cudnnDestroyFilterDescriptor(p->weight);
    if (p->conv) cudnnDestroyConvolutionDescriptor(p->conv);
    free(p);
}

/* The fastest algorithm by cuDNN's estimate, but for:
 * - those whose results change from run to run (some of the gradients' add
 *   in whatever order threads arrive);
 * - Winograd's, unless the kernel is 3x3: with 5x5 ones it was off by up to
 *   4e-3 of the largest value in f32, against 6e-6 with 3x3. */
#define CHOOSE(perf_t, winograd, get, ...)                                                                        \
    do {                                                                                                \
        perf_t perf[MAXALGO];                                                                           \
        int n = 0;                                                                                      \
        status = get(handle, __VA_ARGS__, MAXALGO, &n, perf);                                           \
        if (status != CUDNN_STATUS_SUCCESS) return status;                                              \
        status = CUDNN_STATUS_NOT_SUPPORTED;                                                            \
        for (int i = 0; i < n; i++) {                                                                   \
            if (perf[i].status != CUDNN_STATUS_SUCCESS || perf[i].determinism != CUDNN_DETERMINISTIC) continue; \
            if ((k->Kh != 3 || k->Kw != 3) && (perf[i].algo == winograd || perf[i].algo == winograd##_NONFUSED)) continue; \
            p->algo = (int)perf[i].algo;                                                                \
            status = CUDNN_STATUS_SUCCESS;                                                              \
            break;                                                                                      \
        }                                                                                               \
        if (status != CUDNN_STATUS_SUCCESS) return status;                                              \
    } while (0)

#define TRY(call) do { status = (call); if (status != CUDNN_STATUS_SUCCESS) return status; } while (0)

static cudnnStatus_t plan_setup(plan *p)
{
    const conv_key *k = &p->key;
    const cudnnDataType_t type = k->dtype == MGC_F32 ? CUDNN_DATA_FLOAT : CUDNN_DATA_DOUBLE;
    const int pad[2] = { k->pad, k->pad }, stride[2] = { k->stride, k->stride }, dilation[2] = { 1, 1 };
    cudnnStatus_t status;
    TRY(cudnnCreateTensorDescriptor(&p->image));
    TRY(cudnnCreateTensorDescriptor(&p->output));
    TRY(cudnnCreateFilterDescriptor(&p->weight));
    TRY(cudnnCreateConvolutionDescriptor(&p->conv));
    TRY(cudnnSetTensor4dDescriptor(p->image, CUDNN_TENSOR_NCHW, type, k->N, k->C, k->H, k->W));
    TRY(cudnnSetTensor4dDescriptor(p->output, CUDNN_TENSOR_NCHW, type, k->N, k->Cout, k->OH, k->OW));
    TRY(cudnnSetFilter4dDescriptor(p->weight, type, CUDNN_TENSOR_NCHW, k->Cout, k->C, k->Kh, k->Kw));
    TRY(cudnnSetConvolution2dDescriptor(p->conv, pad[0], pad[1], stride[0], stride[1], dilation[0], dilation[1], CUDNN_CROSS_CORRELATION, type));
    /* By default cuDNN computes f32 convolutions in TF32 (10-bit mantissas,
     * errors of 1e-4) when it finds that faster. This keeps all of f32's. */
    TRY(cudnnSetConvolutionMathType(p->conv, CUDNN_FMA_MATH));
    switch ((direction)k->direction) {
    case FORWARD:
        CHOOSE(cudnnConvolutionFwdAlgoPerf_t, CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, cudnnGetConvolutionForwardAlgorithm_v7, p->image, p->weight, p->conv, p->output);
        return cudnnGetConvolutionForwardWorkspaceSize(handle, p->image, p->weight, p->conv, p->output, (cudnnConvolutionFwdAlgo_t)p->algo, &p->workspace);
    case IMAGE_GRAD:
        CHOOSE(cudnnConvolutionBwdDataAlgoPerf_t, CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD, cudnnGetConvolutionBackwardDataAlgorithm_v7, p->weight, p->output, p->conv, p->image);
        return cudnnGetConvolutionBackwardDataWorkspaceSize(handle, p->weight, p->output, p->conv, p->image, (cudnnConvolutionBwdDataAlgo_t)p->algo, &p->workspace);
    case WEIGHT_GRAD:
        CHOOSE(cudnnConvolutionBwdFilterAlgoPerf_t, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD, cudnnGetConvolutionBackwardFilterAlgorithm_v7, p->image, p->output, p->conv, p->weight);
        return cudnnGetConvolutionBackwardFilterWorkspaceSize(handle, p->image, p->output, p->conv, p->weight, (cudnnConvolutionBwdFilterAlgo_t)p->algo, &p->workspace);
    }
    return CUDNN_STATUS_BAD_PARAM;
}

static plan *plan_for(const conv_key *key)
{
    const int *words = (const int *)key;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof(*key) / sizeof(int); i++) h = (h ^ (uint32_t)words[i]) * 16777619u;
    h = (h ^ (h >> 16)) % BUCKETS;
    for (plan *p = plans[h]; p; p = p->next)
        if (memcmp(&p->key, key, sizeof(*key)) == 0) return p;

    if (nplans >= MAXPLANS) {
        for (int i = 0; i < BUCKETS; i++)
            for (plan *p = plans[i], *next; p; p = next) {
                next = p->next;
                plan_free(p);
            }
        memset(plans, 0, sizeof(plans));
        nplans = 0;
    }
    plan *p = calloc(1, sizeof(*p));
    if (!p) rb_memerror();
    p->key = *key;
    cudnnStatus_t status = plan_setup(p);
    if (status != CUDNN_STATUS_SUCCESS) plan_free(p);
    check(status, "planning a convolution");
    p->next = plans[h];
    plans[h] = p;
    nplans++;
    return p;
}

/* ---------- arguments ---------- */

static mgc_array *operand(VALUE v, const char *name)
{
    mgc_array *a = mgc_get(v);
    if (a->dtype == MGC_I32) rb_raise(rb_eArgError, "%s must be f32 or f64, got i32", name);
    if (a->ndim != 4) rb_raise(rb_eArgError, "%s has %d dimensions", name, a->ndim);
    if (!mgc_contiguous(a)) rb_raise(rb_eArgError, "%s must be contiguous", name);
    for (int i = 0; i < 4; i++) if (a->shape[i] > INT_MAX) rb_raise(rb_eArgError, "%s is too large", name);
    return a;
}

static void same_dtype(const mgc_array *a, const mgc_array *b, const char *what)
{
    if (a->dtype != b->dtype) rb_raise(rb_eArgError, "%s: dtypes differ", what);
}

static void pair(VALUE ary, const char *name, int *a, int *b)
{
    Check_Type(ary, T_ARRAY);
    if (RARRAY_LEN(ary) != 2) rb_raise(rb_eArgError, "%s must be [h, w]", name);
    *a = NUM2INT(rb_ary_entry(ary, 0));
    *b = NUM2INT(rb_ary_entry(ary, 1));
}

static void check_window(const conv_key *k)
{
    if (k->Kh <= 0 || k->Kw <= 0) rb_raise(rb_eArgError, "kernel size must be positive, got %dx%d", k->Kh, k->Kw);
    if (k->stride <= 0) rb_raise(rb_eArgError, "stride must be positive, got %d", k->stride);
    if (k->pad < 0) rb_raise(rb_eArgError, "padding must be >= 0, got %d", k->pad);
}

static int out_size(int in, int k, int stride, int pad)
{
    int64_t room = (int64_t)in + 2 * (int64_t)pad - k;
    if (room < 0) rb_raise(rb_eArgError, "the window (%d) is larger than the padded input (%ld)", k, (long)(room + k));
    return (int)(room / stride + 1);
}

/* Runs the plan of key: a and b are the two operands, in the order of
 * cuDNN's function, and the result is a fresh array of the shape. */
static VALUE run(const conv_key *key, VALUE va, VALUE vb, const ssize_t *shape)
{
    const mgc_array *a = mgc_get(va), *b = mgc_get(vb);
    enter();
    VALUE vy = mgc_new(key->dtype, 4, shape);
    mgc_array *y = mgc_get(vy);
    if (y->size == 0) return vy;
    if (a->size == 0 || b->size == 0) {
        const double zero = 0.0;
        mgc_fill(y, &zero);
        return vy;
    }

    const plan *p = plan_for(key);
    /* The workspace goes back to the pool at once: whatever gets it next is
     * queued behind this convolution (see mg_cuda.h). */
    ssize_t words = (ssize_t)((p->workspace + 7) / 8);
    VALUE vwork = mgc_new(MGC_F64, 1, &words);
    void *work = words ? (void *)mgc_data(mgc_get(vwork)) : NULL;
    const void *pa = (const void *)mgc_data(a), *pb = (const void *)mgc_data(b);
    void *py = (void *)mgc_data(y);
    const float onef = 1.0f, zerof = 0.0f;
    const double oned = 1.0, zerod = 0.0;
    const int f32 = key->dtype == MGC_F32;
    const void *one = f32 ? (const void *)&onef : &oned, *zero = f32 ? (const void *)&zerof : &zerod;
    cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
    switch ((direction)key->direction) {
    case FORWARD:
        status = cudnnConvolutionForward(handle, one, p->image, pa, p->weight, pb, p->conv, (cudnnConvolutionFwdAlgo_t)p->algo, work, p->workspace, zero, p->output, py);
        break;
    case IMAGE_GRAD:
        status = cudnnConvolutionBackwardData(handle, one, p->weight, pa, p->output, pb, p->conv, (cudnnConvolutionBwdDataAlgo_t)p->algo, work, p->workspace, zero, p->image, py);
        break;
    case WEIGHT_GRAD:
        status = cudnnConvolutionBackwardFilter(handle, one, p->image, pa, p->output, pb, p->conv, (cudnnConvolutionBwdFilterAlgo_t)p->algo, work, p->workspace, zero, p->weight, py);
        break;
    }
    check(status, "a convolution");
    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    RB_GC_GUARD(vwork);
    return vy;
}

/* ---------- the three convolutions: contiguous operands ---------- */

/* CUDA.conv2d(x, w, stride, padding): [N, Cout, OH, OW]. */
static VALUE cuda_conv2d(VALUE mod, VALUE vx, VALUE vw, VALUE vstride, VALUE vpad)
{
    mgc_array *x = operand(vx, "x"), *w = operand(vw, "w");
    same_dtype(x, w, "conv2d");
    if (w->shape[1] != x->shape[1]) rb_raise(rb_eArgError, "conv2d: x has %ld channels, w expects %ld", (long)x->shape[1], (long)w->shape[1]);
    conv_key k = { .direction = FORWARD, .dtype = x->dtype, .N = (int)x->shape[0], .C = (int)x->shape[1], .H = (int)x->shape[2], .W = (int)x->shape[3],
                   .Cout = (int)w->shape[0], .Kh = (int)w->shape[2], .Kw = (int)w->shape[3], .stride = NUM2INT(vstride), .pad = NUM2INT(vpad) };
    check_window(&k);
    k.OH = out_size(k.H, k.Kh, k.stride, k.pad);
    k.OW = out_size(k.W, k.Kw, k.stride, k.pad);
    ssize_t shape[4] = { k.N, k.Cout, k.OH, k.OW };
    return run(&k, vx, vw, shape);
}

/* CUDA.conv2d_weight_grad(x, g, kernel, stride, padding): the gradient
 * [Cout, C, Kh, Kw] of a convolution's weight, given x and the output
 * gradient g [N, Cout, OH, OW]. */
static VALUE cuda_conv2d_weight_grad(VALUE mod, VALUE vx, VALUE vg, VALUE vkernel, VALUE vstride, VALUE vpad)
{
    mgc_array *x = operand(vx, "x"), *g = operand(vg, "g");
    same_dtype(x, g, "conv2d_weight_grad");
    conv_key k = { .direction = WEIGHT_GRAD, .dtype = x->dtype, .N = (int)x->shape[0], .C = (int)x->shape[1], .H = (int)x->shape[2], .W = (int)x->shape[3],
                   .Cout = (int)g->shape[1], .stride = NUM2INT(vstride), .pad = NUM2INT(vpad) };
    pair(vkernel, "kernel", &k.Kh, &k.Kw);
    check_window(&k);
    k.OH = out_size(k.H, k.Kh, k.stride, k.pad);
    k.OW = out_size(k.W, k.Kw, k.stride, k.pad);
    if (g->shape[0] != k.N || g->shape[2] != k.OH || g->shape[3] != k.OW)
        rb_raise(rb_eArgError, "conv2d_weight_grad: g's shape doesn't match the convolution's output");
    ssize_t shape[4] = { k.Cout, k.C, k.Kh, k.Kw };
    return run(&k, vx, vg, shape);
}

/* CUDA.conv_transpose2d(x, w, stride, padding, output_padding): x [N, Cin,
 * H, W], w [Cin, Cout, Kh, Kw]; [N, Cout, OH, OW] with OH = (H - 1) stride
 * - 2 padding + Kh + output_padding[0] (likewise OW). The gradient with
 * respect to its image of a convolution that gives x. */
static VALUE cuda_conv_transpose2d(VALUE mod, VALUE vx, VALUE vw, VALUE vstride, VALUE vpad, VALUE voutpad)
{
    mgc_array *x = operand(vx, "x"), *w = operand(vw, "w");
    same_dtype(x, w, "conv_transpose2d");
    if (w->shape[0] != x->shape[1]) rb_raise(rb_eArgError, "conv_transpose2d: x has %ld channels, w expects %ld", (long)x->shape[1], (long)w->shape[0]);
    int oph, opw;
    pair(voutpad, "output_padding", &oph, &opw);
    conv_key k = { .direction = IMAGE_GRAD, .dtype = x->dtype, .N = (int)x->shape[0], .C = (int)w->shape[1], .Cout = (int)x->shape[1],
                   .Kh = (int)w->shape[2], .Kw = (int)w->shape[3], .OH = (int)x->shape[2], .OW = (int)x->shape[3], .stride = NUM2INT(vstride), .pad = NUM2INT(vpad) };
    check_window(&k);
    if (oph < 0 || opw < 0 || oph >= k.stride || opw >= k.stride) rb_raise(rb_eArgError, "output_padding must be in 0...stride");
    int64_t H = ((int64_t)k.OH - 1) * k.stride - 2 * (int64_t)k.pad + k.Kh + oph, W = ((int64_t)k.OW - 1) * k.stride - 2 * (int64_t)k.pad + k.Kw + opw;
    if (H <= 0 || W <= 0) rb_raise(rb_eArgError, "conv_transpose2d: empty output");
    if (H > INT_MAX || W > INT_MAX) rb_raise(rb_eArgError, "conv_transpose2d: output too large");
    k.H = (int)H;
    k.W = (int)W;
    ssize_t shape[4] = { k.N, k.C, k.H, k.W };
    return run(&k, vw, vx, shape);
}

/* CUDA.cudnn_version: [major, minor, patch]; nil where the extension is
 * built without cuDNN, and has no convolutions. */
static VALUE cuda_cudnn_version(VALUE mod)
{
    int v = (int)cudnnGetVersion(); /* major * 10000 + minor * 100 + patch */
    return rb_ary_new_from_args(3, INT2NUM(v / 10000), INT2NUM(v / 100 % 100), INT2NUM(v % 100));
}

void mgc_init_conv(void)
{
    rb_define_module_function(mgc_mCUDA, "cudnn_version", cuda_cudnn_version, 0);
    rb_define_module_function(mgc_mCUDA, "conv2d", cuda_conv2d, 4);
    rb_define_module_function(mgc_mCUDA, "conv2d_weight_grad", cuda_conv2d_weight_grad, 5);
    rb_define_module_function(mgc_mCUDA, "conv_transpose2d", cuda_conv_transpose2d, 5);
}

#else

static VALUE cuda_cudnn_version(VALUE mod) { return Qnil; }

void mgc_init_conv(void)
{
    rb_define_module_function(mgc_mCUDA, "cudnn_version", cuda_cudnn_version, 0);
}

#endif
