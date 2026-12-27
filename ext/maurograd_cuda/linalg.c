/* Matrix products, through cuBLAS. */
#include "mg_cuda.h"
#include <cublas_v2.h>

/* cuBLAS's state for the GPU's context: made at the first product, never
 * destroyed. */
static cublasHandle_t handle;

static void check(cublasStatus_t status, const char *what)
{
    if (status != CUBLAS_STATUS_SUCCESS) rb_raise(mgc_eError, "%s: cuBLAS: %s", what, cublasGetStatusString(status));
}

static void enter(void)
{
    mgc_enter();
    if (handle) return;
    cublasHandle_t h;
    check(cublasCreate(&h), "starting cuBLAS");
    /* In the backend's stream, in order with its kernels. */
    cublasStatus_t status = cublasSetStream(h, mgc_stream());
    if (status != CUBLAS_STATUS_SUCCESS) cublasDestroy(h);
    check(status, "starting cuBLAS");
    handle = h;
}

/* How BLAS reads a matrix, as in ext/maurograd_cpu/linalg.c: its own
 * row-major layout (leading dimension ld), or as the transpose of a
 * row-major matrix (a transposed view). 0 if it can't: it needs a
 * contiguous copy. */
static int blas_layout(const mgc_array *x, int *transposed, int64_t *ld)
{
    ssize_t rows = x->shape[0], cols = x->shape[1];
    *transposed = 0;
    if (rows <= 1 || cols <= 1) {
        *ld = cols > 1 ? cols : 1;
        return mgc_contiguous(x);
    }
    if (x->strides[1] == 1 && x->strides[0] >= cols) {
        *ld = x->strides[0];
        return 1;
    }
    if (x->strides[0] == 1 && x->strides[1] >= rows) {
        *transposed = 1;
        *ld = x->strides[1];
        return 1;
    }
    return 0;
}

static mgc_array *matrix(VALUE v)
{
    mgc_array *x = mgc_get(v);
    if (x->ndim != 2) rb_raise(rb_eArgError, "matmul needs a matrix, got %d dimensions", x->ndim);
    return x;
}

/* CUDA.blas_layout?(x): whether BLAS can read the matrix in place. */
static VALUE cuda_blas_layout_p(VALUE mod, VALUE vx)
{
    int transposed;
    int64_t ld;
    return blas_layout(matrix(vx), &transposed, &ld) ? Qtrue : Qfalse;
}

/* CUDA.matmul(a, b, transpose_a, transpose_b): op(a) op(b), op(x) = x or
 * its transpose, for matrices BLAS can read (CUDA.blas_layout?). */
static VALUE cuda_matmul(VALUE mod, VALUE va, VALUE vb, VALUE vta, VALUE vtb)
{
    mgc_array *a = matrix(va), *b = matrix(vb);
    if (a->dtype == MGC_I32) rb_raise(rb_eArgError, "matmul needs f32 or f64, got i32");
    if (a->dtype != b->dtype) rb_raise(rb_eArgError, "matmul: dtypes differ");
    int ta = RTEST(vta), tb = RTEST(vtb);
    ssize_t m = a->shape[ta], k = a->shape[!ta], kb = b->shape[tb], n = b->shape[!tb];
    if (k != kb) rb_raise(rb_eArgError, "matmul: inner dimensions differ (%ld and %ld)", (long)k, (long)kb);
    int fa, fb;
    int64_t lda, ldb;
    if (!blas_layout(a, &fa, &lda) || !blas_layout(b, &fb, &ldb)) rb_raise(rb_eArgError, "matmul: BLAS can't read this layout");

    enter();
    ssize_t shape[2] = { m, n };
    VALUE vc = mgc_new(a->dtype, 2, shape);
    mgc_array *c = mgc_get(vc);
    if (c->size == 0) return vc;
    if (k == 0) {
        double zero = 0.0;
        mgc_fill(c, &zero);
        return vc;
    }

    /* cuBLAS is column-major: to it our matrices are their transposes, so
     * it computes c' = op(b)' op(a)', the operands swapped. */
    cublasOperation_t opa = (fa ^ ta) ? CUBLAS_OP_T : CUBLAS_OP_N, opb = (fb ^ tb) ? CUBLAS_OP_T : CUBLAS_OP_N;
    CUdeviceptr pa = mgc_data(a), pb = mgc_data(b), pc = mgc_data(c);
    cublasStatus_t status;
    if (a->dtype == MGC_F32) {
        const float one = 1.0f, zero = 0.0f;
        status = cublasSgemm_64(handle, opb, opa, n, m, k, &one, (const float *)pb, ldb, (const float *)pa, lda, &zero, (float *)pc, n);
    } else {
        const double one = 1.0, zero = 0.0;
        status = cublasDgemm_64(handle, opb, opa, n, m, k, &one, (const double *)pb, ldb, (const double *)pa, lda, &zero, (double *)pc, n);
    }
    check(status, "a matrix product");
    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    return vc;
}

void mgc_init_linalg(void)
{
    rb_define_module_function(mgc_mCUDA, "blas_layout?", cuda_blas_layout_p, 1);
    rb_define_module_function(mgc_mCUDA, "matmul", cuda_matmul, 4);
}
