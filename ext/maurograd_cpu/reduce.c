/* Reductions over any set of axes. The iterator walks the input, with an
 * accumulator array laid over it whose strides are 0 along the reduced
 * axes: an inner loop with output stride 0 reduces into one value. Sums
 * accumulate in double (int64 for i32), so f32 sums don't drift. */
#include "mg_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------- inner loops ---------- */

#define SUM_LOOP(fname, T, ACC)                                                                     \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                               \
        (void)aux;                                                                                  \
        const char *p = in[0];                                                                      \
        if (os == 0) {                                                                              \
            ACC part[8] = {0};                                                                      \
            size_t i = 0;                                                                           \
            if (is[0] == (ssize_t)sizeof(T)) {                                                      \
                const T *xs = (const T *)p;                                                         \
                for (; i + 8 <= n; i += 8)                                                          \
                    for (int l = 0; l < 8; l++) part[l] += (ACC)xs[i + l];                          \
                for (; i < n; i++) part[0] += (ACC)xs[i];                                           \
            } else {                                                                                \
                for (; i < n; i++, p += is[0]) part[0] += (ACC) * (const T *)p;                     \
            }                                                                                       \
            ACC s = 0;                                                                              \
            for (int l = 0; l < 8; l++) s += part[l];                                               \
            *(ACC *)out += s;                                                                       \
        } else if (is[0] == (ssize_t)sizeof(T) && os == (ssize_t)sizeof(ACC)) {                    \
            const T *restrict xs = (const T *)p;                                                    \
            ACC *restrict acc = (ACC *)out;                                                         \
            for (size_t i = 0; i < n; i++) acc[i] += (ACC)xs[i];                                    \
        } else {                                                                                    \
            for (size_t i = 0; i < n; i++, p += is[0], out += os) *(ACC *)out += (ACC) * (const T *)p; \
        }                                                                                           \
    }

SUM_LOOP(sum_f32, float, double)
SUM_LOOP(sum_f64, double, double)
SUM_LOOP(sum_i32, int32_t, int64_t)

/* NaN wins: once the running maximum is NaN it stays NaN. */
#define FMAX(m, v) (((v) > (m) || (v) != (v)) ? (v) : (m))

/* Floats: a contiguous run reduced into one value keeps 8 running maxima
 * and a NaN flag apart, so that the loop vectorizes; NaN wins. */
#define FMAX_LOOP(fname, T)                                                                         \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                               \
        (void)aux;                                                                                  \
        const char *p = in[0];                                                                      \
        if (os == 0 && is[0] == (ssize_t)sizeof(T)) {                                               \
            const T *xs = (const T *)p;                                                             \
            T m = *(T *)out;                                                                        \
            T part[8] = { m, m, m, m, m, m, m, m };                                                 \
            int nan = m != m;                                                                       \
            size_t i = 0;                                                                           \
            for (; i + 8 <= n; i += 8)                                                              \
                for (int l = 0; l < 8; l++) {                                                       \
                    T v = xs[i + l];                                                                \
                    nan |= v != v;                                                                  \
                    part[l] = v > part[l] ? v : part[l];                                            \
                }                                                                                   \
            for (; i < n; i++) { T v = xs[i]; nan |= v != v; part[0] = v > part[0] ? v : part[0]; } \
            for (int l = 1; l < 8; l++) part[0] = part[l] > part[0] ? part[l] : part[0];            \
            *(T *)out = nan ? (T)NAN : part[0];                                                     \
        } else if (os == 0) {                                                                       \
            T m = *(T *)out;                                                                        \
            for (size_t i = 0; i < n; i++, p += is[0]) { T v = *(const T *)p; m = FMAX(m, v); }     \
            *(T *)out = m;                                                                          \
        } else {                                                                                    \
            for (size_t i = 0; i < n; i++, p += is[0], out += os) {                                 \
                T v = *(const T *)p, m = *(T *)out;                                                 \
                *(T *)out = FMAX(m, v);                                                             \
            }                                                                                       \
        }                                                                                           \
    }

FMAX_LOOP(max_f32, float)
FMAX_LOOP(max_f64, double)

static void max_i32(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux)
{
    const char *p = in[0];
    if (os == 0) {
        int32_t m = *(int32_t *)out;
        for (size_t i = 0; i < n; i++, p += is[0]) { int32_t v = *(const int32_t *)p; m = v > m ? v : m; }
        *(int32_t *)out = m;
    } else {
        for (size_t i = 0; i < n; i++, p += is[0], out += os) {
            int32_t v = *(const int32_t *)p, m = *(int32_t *)out;
            *(int32_t *)out = v > m ? v : m;
        }
    }
}

/* ---------- driver ---------- */

/* The reduced axes of x as a mask (negative axes count from the end). */
static void parse_axes(const mg_array *x, VALUE vaxes, int *mask)
{
    for (int i = 0; i < x->ndim; i++) mask[i] = 0;
    if (NIL_P(vaxes)) {
        for (int i = 0; i < x->ndim; i++) mask[i] = 1;
        return;
    }
    Check_Type(vaxes, T_ARRAY);
    for (long k = 0; k < RARRAY_LEN(vaxes); k++) {
        long axis = NUM2LONG(rb_ary_entry(vaxes, k));
        if (axis < 0) axis += x->ndim;
        if (axis < 0 || axis >= x->ndim) rb_raise(rb_eArgError, "axis %ld is out of range for rank %d", NUM2LONG(rb_ary_entry(vaxes, k)), x->ndim);
        if (mask[axis]) rb_raise(rb_eArgError, "axis %ld is repeated", axis);
        mask[axis] = 1;
    }
}

static VALUE reduce(VALUE vx, VALUE vaxes, VALUE vkeep, int is_max)
{
    mg_array *x = mg_get(vx);
    int mask[MG_MAXDIM];
    parse_axes(x, vaxes, mask);
    int any = 0;
    for (int i = 0; i < x->ndim; i++) any |= mask[i];
    if (!any) return vx; /* nothing to reduce: the identity */

    /* The result's shape with the reduced axes kept as 1s, and the
     * accumulator's strides over x's shape (0 along reduced axes). */
    ssize_t kshape[MG_MAXDIM], kstrides[MG_MAXDIM];
    for (int i = 0; i < x->ndim; i++) kshape[i] = mask[i] ? 1 : x->shape[i];
    mg_contiguous_strides(x->ndim, kshape, kstrides);
    size_t outsize = 1;
    for (int i = 0; i < x->ndim; i++) outsize *= (size_t)kshape[i];

    /* The accumulator: double (int64 for i32) for sums, x's dtype for max. */
    mg_dtype acc_dtype = is_max ? x->dtype : MG_F64; /* (MG_F64: an 8-byte slot) */
    size_t accsz = mg_itemsize(acc_dtype);
    mg_storage storage = { 1, outsize * accsz, ruby_xcalloc(outsize ? outsize : 1, accsz) };
    if (is_max) {
        for (size_t i = 0; i < outsize; i++) {
            switch (x->dtype) {
            case MG_F32: ((float *)storage.data)[i] = -INFINITY; break;
            case MG_F64: ((double *)storage.data)[i] = -INFINITY; break;
            default: ((int32_t *)storage.data)[i] = INT32_MIN; break;
            }
        }
    }
    mg_array acc = { 0 };
    acc.storage = &storage;
    acc.dtype = acc_dtype;
    acc.ndim = x->ndim;
    acc.size = x->size;
    for (int i = 0; i < x->ndim; i++) {
        acc.shape[i] = x->shape[i];
        acc.strides[i] = mask[i] ? 0 : kstrides[i];
    }

    static const mg_loop sums[3] = { sum_f32, sum_f64, sum_i32 };
    static const mg_loop maxes[3] = { max_f32, max_f64, max_i32 };
    mg_iterate(1, &x, &acc, (is_max ? maxes : sums)[x->dtype], NULL);

    /* The result, in x's dtype. */
    ssize_t shape[MG_MAXDIM];
    int ndim = 0;
    for (int i = 0; i < x->ndim; i++) {
        if (RTEST(vkeep)) shape[ndim++] = kshape[i];
        else if (!mask[i]) shape[ndim++] = x->shape[i];
    }
    VALUE vy = mg_new(x->dtype, ndim, shape);
    void *y = mg_data(mg_get(vy));
    if (is_max) {
        memcpy(y, storage.data, outsize * accsz);
    } else {
        switch (x->dtype) {
        case MG_F32: for (size_t i = 0; i < outsize; i++) ((float *)y)[i] = (float)((double *)storage.data)[i]; break;
        case MG_F64: memcpy(y, storage.data, outsize * 8); break;
        default: for (size_t i = 0; i < outsize; i++) ((int32_t *)y)[i] = (int32_t)((int64_t *)storage.data)[i]; break;
        }
    }
    ruby_xfree(storage.data);
    RB_GC_GUARD(vx);
    return vy;
}

/* CPU.reduce_sum(x, axes, keepdims): axes an Array (nil: all). */
static VALUE cpu_reduce_sum(VALUE mod, VALUE x, VALUE axes, VALUE keep) { return reduce(x, axes, keep, 0); }

/* CPU.reduce_max(x, axes, keepdims) */
static VALUE cpu_reduce_max(VALUE mod, VALUE x, VALUE axes, VALUE keep) { return reduce(x, axes, keep, 1); }

void mg_init_reduce(void)
{
    rb_define_module_function(mg_mCPU, "reduce_sum", cpu_reduce_sum, 3);
    rb_define_module_function(mg_mCPU, "reduce_max", cpu_reduce_max, 3);
}
