/* Linear algebra: matmul through CBLAS (a transposed view goes to BLAS as
 * a transpose flag, not a copy), and solve, inv and logdet through
 * LAPACK's LU factorization (getrf/getrs/getri), f32 and f64. */
#include "mg_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef MAUROGRAD_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
typedef __LAPACK_int lapack_int_t;
#define LAPACK_CONST const
#else
#include <cblas.h>
typedef int lapack_int_t;
#define LAPACK_CONST
/* LAPACK's Fortran entry points, which OpenBLAS includes. */
extern void sgetrf_(lapack_int_t *m, lapack_int_t *n, float *a, lapack_int_t *lda, lapack_int_t *ipiv, lapack_int_t *info);
extern void dgetrf_(lapack_int_t *m, lapack_int_t *n, double *a, lapack_int_t *lda, lapack_int_t *ipiv, lapack_int_t *info);
extern void sgetrs_(char *trans, lapack_int_t *n, lapack_int_t *nrhs, float *a, lapack_int_t *lda, lapack_int_t *ipiv, float *b, lapack_int_t *ldb, lapack_int_t *info);
extern void dgetrs_(char *trans, lapack_int_t *n, lapack_int_t *nrhs, double *a, lapack_int_t *lda, lapack_int_t *ipiv, double *b, lapack_int_t *ldb, lapack_int_t *info);
extern void sgetri_(lapack_int_t *n, float *a, lapack_int_t *lda, lapack_int_t *ipiv, float *work, lapack_int_t *lwork, lapack_int_t *info);
extern void dgetri_(lapack_int_t *n, double *a, lapack_int_t *lda, lapack_int_t *ipiv, double *work, lapack_int_t *lwork, lapack_int_t *info);
#endif

static void float_check(const char *name, const mg_array *a)
{
    if (!mg_is_float(a->dtype)) rb_raise(rb_eArgError, "%s needs f32 or f64, got i32", name);
}

static void matrix_check(const char *name, const mg_array *a)
{
    if (a->ndim != 2) rb_raise(rb_eArgError, "%s needs a matrix, got %d dimensions", name, a->ndim);
}

/* ---------- matmul ---------- */

/* How BLAS reads a 2-D operand: its own row-major layout (leading
 * dimension ld), or as the transpose of a row-major matrix (a transposed
 * view), else from a contiguous copy (*keep holds it). */
static const void *blas_operand(VALUE v, int *transposed, int *ld, VALUE *keep)
{
    mg_array *x = mg_get(v);
    ssize_t rows = x->shape[0], cols = x->shape[1];
    *keep = v;
    if (rows <= 1 || cols <= 1) {
        /* Vectors: copy if not contiguous, then any ld works. */
        *keep = mg_contiguous_copy(v);
        *transposed = 0;
        *ld = (int)(cols > 1 ? cols : 1);
        return mg_data(mg_get(*keep));
    }
    if (x->strides[1] == 1 && x->strides[0] >= cols) {
        *transposed = 0;
        *ld = (int)x->strides[0];
        return mg_data(x);
    }
    if (x->strides[0] == 1 && x->strides[1] >= rows) {
        *transposed = 1;
        *ld = (int)x->strides[1];
        return mg_data(x);
    }
    *keep = mg_contiguous_copy(v);
    *transposed = 0;
    *ld = (int)cols;
    return mg_data(mg_get(*keep));
}

/* CPU.matmul(a, b, transpose_a, transpose_b): op(a) op(b), op(x) = x or
 * its transpose. */
static VALUE cpu_matmul(VALUE mod, VALUE va, VALUE vb, VALUE vta, VALUE vtb)
{
    mg_array *a = mg_get(va), *b = mg_get(vb);
    matrix_check("matmul", a);
    matrix_check("matmul", b);
    float_check("matmul", a);
    if (a->dtype != b->dtype) rb_raise(rb_eArgError, "matmul: dtypes differ");
    int ta = RTEST(vta), tb = RTEST(vtb);
    ssize_t m = ta ? a->shape[1] : a->shape[0], k = ta ? a->shape[0] : a->shape[1];
    ssize_t kb = tb ? b->shape[1] : b->shape[0], n = tb ? b->shape[0] : b->shape[1];
    if (k != kb) rb_raise(rb_eArgError, "matmul: inner dimensions differ (%ld and %ld)", (long)k, (long)kb);

    ssize_t shape[2] = { m, n };
    VALUE vc = mg_new_zeroed(a->dtype, 2, shape);
    if (m == 0 || n == 0 || k == 0) return vc;

    int fa, fb, lda, ldb;
    VALUE keep_a, keep_b;
    const void *pa = blas_operand(va, &fa, &lda, &keep_a);
    const void *pb = blas_operand(vb, &fb, &ldb, &keep_b);
    enum CBLAS_TRANSPOSE opa = (fa ^ ta) ? CblasTrans : CblasNoTrans;
    enum CBLAS_TRANSPOSE opb = (fb ^ tb) ? CblasTrans : CblasNoTrans;
    void *pc = mg_data(mg_get(vc));
    mg_signals old;
    mg_block_timer_signals(&old);
    if (a->dtype == MG_F32)
        cblas_sgemm(CblasRowMajor, opa, opb, (int)m, (int)n, (int)k, 1.0f, pa, lda, pb, ldb, 0.0f, pc, (int)n);
    else
        cblas_dgemm(CblasRowMajor, opa, opb, (int)m, (int)n, (int)k, 1.0, pa, lda, pb, ldb, 0.0, pc, (int)n);
    mg_restore_signals(&old);
    RB_GC_GUARD(keep_a);
    RB_GC_GUARD(keep_b);
    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    return vc;
}

/* ---------- LU ---------- */

/* A column-major copy, in the array's dtype, of a matrix (or of a vector
 * as one column), into dst. */
static void to_column_major(const mg_array *x, void *dst)
{
    ssize_t rows = x->shape[0], cols = x->ndim == 2 ? x->shape[1] : 1;
    ssize_t s0 = x->strides[0], s1 = x->ndim == 2 ? x->strides[1] : 0;
    const char *base = mg_data(x);
    for (ssize_t i = 0; i < rows; i++)
        for (ssize_t j = 0; j < cols; j++) {
            ssize_t off = i * s0 + j * s1;
            if (x->dtype == MG_F32) ((float *)dst)[i + j * rows] = ((const float *)base)[off];
            else ((double *)dst)[i + j * rows] = ((const double *)base)[off];
        }
}

static void from_column_major(const void *src, mg_array *y)
{
    ssize_t rows = y->shape[0], cols = y->ndim == 2 ? y->shape[1] : 1;
    char *base = mg_data(y);
    for (ssize_t i = 0; i < rows; i++)
        for (ssize_t j = 0; j < cols; j++) {
            if (y->dtype == MG_F32) ((float *)base)[i * cols + j] = ((const float *)src)[i + j * rows];
            else ((double *)base)[i * cols + j] = ((const double *)src)[i + j * rows];
        }
}

/* LU-factors a column-major copy of the square matrix a; returns LAPACK's
 * info (> 0: singular). */
static lapack_int_t lu(const mg_array *a, void *lu_data, lapack_int_t *ipiv)
{
    lapack_int_t n = (lapack_int_t)a->shape[0], info = 0;
    to_column_major(a, lu_data);
    if (n == 0) return 0;
    mg_signals old;
    mg_block_timer_signals(&old);
    if (a->dtype == MG_F32) sgetrf_(&n, &n, lu_data, &n, ipiv, &info);
    else dgetrf_(&n, &n, lu_data, &n, ipiv, &info);
    mg_restore_signals(&old);
    if (info < 0) rb_raise(rb_eRuntimeError, "getrf: illegal argument %d", (int)-info);
    return info;
}

static void square_check(const char *name, const mg_array *a)
{
    matrix_check(name, a);
    float_check(name, a);
    if (a->shape[0] != a->shape[1]) rb_raise(rb_eArgError, "%s needs a square matrix, got %ldx%ld", name, (long)a->shape[0], (long)a->shape[1]);
}

/* CPU.solve(a, b): x with a x = b, for b [n] or [n, k]. Raises
 * ArgumentError for a singular a. */
static VALUE cpu_solve(VALUE mod, VALUE va, VALUE vb)
{
    mg_array *a = mg_get(va), *b = mg_get(vb);
    square_check("solve", a);
    if (b->dtype != a->dtype) rb_raise(rb_eArgError, "solve: dtypes differ");
    if ((b->ndim != 1 && b->ndim != 2) || b->shape[0] != a->shape[0])
        rb_raise(rb_eArgError, "solve: b must be [n] or [n, k] with n = %ld", (long)a->shape[0]);
    lapack_int_t n = (lapack_int_t)a->shape[0], nrhs = (lapack_int_t)(b->ndim == 2 ? b->shape[1] : 1), info = 0;
    size_t isz = mg_itemsize(a->dtype);
    void *lu_data = ruby_xmalloc2((size_t)n * n + 1, isz);
    void *rhs = ruby_xmalloc2((size_t)n * nrhs + 1, isz);
    lapack_int_t *ipiv = ruby_xmalloc2((size_t)n + 1, sizeof(lapack_int_t));
    lapack_int_t singular = lu(a, lu_data, ipiv);
    if (singular) {
        ruby_xfree(lu_data); ruby_xfree(rhs); ruby_xfree(ipiv);
        rb_raise(rb_eArgError, "solve: singular matrix");
    }
    to_column_major(b, rhs);
    char trans = 'N';
    if (n > 0 && nrhs > 0) {
        mg_signals old;
        mg_block_timer_signals(&old);
        if (a->dtype == MG_F32) sgetrs_(&trans, &n, &nrhs, lu_data, &n, ipiv, rhs, &n, &info);
        else dgetrs_(&trans, &n, &nrhs, lu_data, &n, ipiv, rhs, &n, &info);
        mg_restore_signals(&old);
    }
    VALUE vx = mg_new(a->dtype, b->ndim, b->shape);
    from_column_major(rhs, mg_get(vx));
    ruby_xfree(lu_data); ruby_xfree(rhs); ruby_xfree(ipiv);
    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    return vx;
}

/* CPU.inv(a): the inverse. Raises ArgumentError for a singular a. */
static VALUE cpu_inv(VALUE mod, VALUE va)
{
    mg_array *a = mg_get(va);
    square_check("inv", a);
    lapack_int_t n = (lapack_int_t)a->shape[0], info = 0, lwork = n > 0 ? 64 * n : 1;
    size_t isz = mg_itemsize(a->dtype);
    void *lu_data = ruby_xmalloc2((size_t)n * n + 1, isz);
    void *work = ruby_xmalloc2((size_t)lwork, isz);
    lapack_int_t *ipiv = ruby_xmalloc2((size_t)n + 1, sizeof(lapack_int_t));
    if (lu(a, lu_data, ipiv)) {
        ruby_xfree(lu_data); ruby_xfree(work); ruby_xfree(ipiv);
        rb_raise(rb_eArgError, "inv: singular matrix");
    }
    if (n > 0) {
        mg_signals old;
        mg_block_timer_signals(&old);
        if (a->dtype == MG_F32) sgetri_(&n, lu_data, &n, ipiv, work, &lwork, &info);
        else dgetri_(&n, lu_data, &n, ipiv, work, &lwork, &info);
        mg_restore_signals(&old);
    }
    VALUE vy = mg_new(a->dtype, 2, a->shape);
    from_column_major(lu_data, mg_get(vy));
    ruby_xfree(lu_data); ruby_xfree(work); ruby_xfree(ipiv);
    RB_GC_GUARD(va);
    return vy;
}

/* CPU.logdet(a): log |det a|, a 0-d array; -Infinity for a singular a. */
static VALUE cpu_logdet(VALUE mod, VALUE va)
{
    mg_array *a = mg_get(va);
    square_check("logdet", a);
    lapack_int_t n = (lapack_int_t)a->shape[0];
    size_t isz = mg_itemsize(a->dtype);
    void *lu_data = ruby_xmalloc2((size_t)n * n + 1, isz);
    lapack_int_t *ipiv = ruby_xmalloc2((size_t)n + 1, sizeof(lapack_int_t));
    double total = 0.0;
    if (lu(a, lu_data, ipiv)) {
        total = -INFINITY;
    } else {
        for (lapack_int_t i = 0; i < n; i++) {
            double d = a->dtype == MG_F32 ? ((float *)lu_data)[i + i * n] : ((double *)lu_data)[i + i * n];
            total += log(fabs(d));
        }
    }
    ruby_xfree(lu_data);
    ruby_xfree(ipiv);
    VALUE vy = mg_new(a->dtype, 0, NULL);
    if (a->dtype == MG_F32) *(float *)mg_data(mg_get(vy)) = (float)total;
    else *(double *)mg_data(mg_get(vy)) = total;
    RB_GC_GUARD(va);
    return vy;
}

void mg_init_linalg(void)
{
    rb_define_module_function(mg_mCPU, "matmul", cpu_matmul, 4);
    rb_define_module_function(mg_mCPU, "solve", cpu_solve, 2);
    rb_define_module_function(mg_mCPU, "inv", cpu_inv, 1);
    rb_define_module_function(mg_mCPU, "logdet", cpu_logdet, 1);
}
