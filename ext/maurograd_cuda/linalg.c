/* Matrix products, through cuBLAS, and LU factorizations and the solves
 * with them, through cuSOLVER. */
#include "mg_cuda.h"
#include <cublas_v2.h>
#include <cusolverDn.h>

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

/* ---------- LU ---------- */

/* cuSOLVER's state, like cuBLAS's above. Its results are the same at every
 * run: that is its default mode. */
static cusolverDnHandle_t solver;
static cusolverDnParams_t solver_params;

/* (cuSOLVER has no function that describes a status.) */
static void check_solver(cusolverStatus_t status, const char *what)
{
    if (status != CUSOLVER_STATUS_SUCCESS) rb_raise(mgc_eError, "%s: cuSOLVER: status %d", what, (int)status);
}

static void enter_solver(void)
{
    mgc_enter();
    if (solver) return;
    cusolverDnHandle_t h;
    cusolverDnParams_t params = NULL;
    check_solver(cusolverDnCreate(&h), "starting cuSOLVER");
    cusolverStatus_t status = cusolverDnSetStream(h, mgc_stream());
    if (status == CUSOLVER_STATUS_SUCCESS) status = cusolverDnCreateParams(&params);
    if (status != CUSOLVER_STATUS_SUCCESS) cusolverDnDestroy(h);
    check_solver(status, "starting cuSOLVER");
    solver_params = params;
    solver = h;
}

static cudaDataType solver_type(const mgc_array *x) { return x->dtype == MGC_F32 ? CUDA_R_32F : CUDA_R_64F; }

/* A contiguous, square, floating-point matrix that isn't empty. */
static mgc_array *square(const char *name, VALUE v)
{
    mgc_array *a = mgc_get(v);
    if (a->dtype == MGC_I32) rb_raise(rb_eArgError, "%s needs f32 or f64, got i32", name);
    if (a->ndim != 2 || a->shape[0] != a->shape[1] || a->size == 0) rb_raise(rb_eArgError, "%s needs a square matrix", name);
    if (!mgc_contiguous(a)) rb_raise(rb_eArgError, "%s needs a contiguous matrix", name);
    return a;
}

/* CUDA.lu(a): factors a' (its columns are a's rows, as cuSOLVER is
 * column-major) in place, with partial pivoting. Returns the pivots, 64-bit
 * integers in an f64 array, and an i32 array of one element: 0, or the
 * number of the first pivot that is zero.
 *
 * cuSOLVER takes a NaN for a zero, and goes on: the caller must look for
 * them in a. */
static VALUE cuda_lu(VALUE mod, VALUE va)
{
    mgc_array *a = square("lu", va);
    enter_solver();
    const int64_t n = a->shape[0];
    const cudaDataType type = solver_type(a);
    void *pa = (void *)mgc_data(a);
    size_t bytes = 0, host_bytes = 0;
    check_solver(cusolverDnXgetrf_bufferSize(solver, solver_params, n, n, type, pa, n, type, &bytes, &host_bytes), "planning an LU factorization");

    const ssize_t count = n, one = 1, words = (ssize_t)((bytes + 7) / 8);
    VALUE vpivots = mgc_new(MGC_F64, 1, &count), vinfo = mgc_new(MGC_I32, 1, &one), vwork = mgc_new(MGC_F64, 1, &words);
    void *work = words ? (void *)mgc_data(mgc_get(vwork)) : NULL;
    VALUE host = Qnil;
    void *host_work = host_bytes ? ALLOCV(host, host_bytes) : NULL;
    cusolverStatus_t status = cusolverDnXgetrf(solver, solver_params, n, n, type, pa, n, (int64_t *)mgc_data(mgc_get(vpivots)), type,
                                               work, bytes, host_work, host_bytes, (int *)mgc_data(mgc_get(vinfo)));
    if (host_work) {
        mgc_sync(); /* the GPU may still be using it */
        ALLOCV_END(host);
    }
    check_solver(status, "an LU factorization");
    mgc_release(vwork); /* as conv.c's */
    RB_GC_GUARD(va);
    RB_GC_GUARD(vwork);
    return rb_assoc_new(vpivots, vinfo);
}

/* CUDA.lu_solve(lu, pivots, b, transpose): solves, in place, a' x = b, or
 * a x = b with transpose, for a's factors from CUDA.lu and every row of b:
 * [n] or [k, n], contiguous. Returns b. */
static VALUE cuda_lu_solve(VALUE mod, VALUE vlu, VALUE vpivots, VALUE vb, VALUE vtranspose)
{
    mgc_array *lu = square("lu_solve", vlu), *pivots = mgc_get(vpivots), *b = mgc_get(vb);
    const int64_t n = lu->shape[0];
    if (pivots->dtype != MGC_F64 || pivots->ndim != 1 || pivots->shape[0] != n || !mgc_contiguous(pivots)) rb_raise(rb_eArgError, "lu_solve: these are not the matrix's pivots");
    if (b->dtype != lu->dtype) rb_raise(rb_eArgError, "lu_solve: dtypes differ");
    if ((b->ndim != 1 && b->ndim != 2) || b->shape[b->ndim - 1] != n) rb_raise(rb_eArgError, "lu_solve: b must be [n] or [k, n] with n = %ld", (long)n);
    if (!mgc_contiguous(b)) rb_raise(rb_eArgError, "lu_solve needs a contiguous b");
    if (b->size == 0) return vb;

    enter_solver();
    const ssize_t one = 1;
    VALUE vinfo = mgc_new(MGC_I32, 1, &one); /* only tells of illegal arguments, as the status does */
    const cudaDataType type = solver_type(lu);
    check_solver(cusolverDnXgetrs(solver, solver_params, RTEST(vtranspose) ? CUBLAS_OP_T : CUBLAS_OP_N, n, b->ndim == 2 ? b->shape[0] : 1, type, (const void *)mgc_data(lu), n,
                                  (const int64_t *)mgc_data(pivots), type, (void *)mgc_data(b), n, (int *)mgc_data(mgc_get(vinfo))),
                 "solving a linear system");
    mgc_release(vinfo);
    RB_GC_GUARD(vlu);
    RB_GC_GUARD(vpivots);
    RB_GC_GUARD(vinfo);
    return vb;
}

void mgc_init_linalg(void)
{
    rb_define_module_function(mgc_mCUDA, "lu", cuda_lu, 1);
    rb_define_module_function(mgc_mCUDA, "lu_solve", cuda_lu_solve, 4);
    rb_define_module_function(mgc_mCUDA, "blas_layout?", cuda_blas_layout_p, 1);
    rb_define_module_function(mgc_mCUDA, "matmul", cuda_matmul, 4);
}
