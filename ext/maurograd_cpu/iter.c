/* The strided N-d iterator every elementwise kernel runs on, broadcasting,
 * and copies between layouts. */
#include "mg_cpu.h"
#include <string.h>

#define MG_MAXIN 4

int mg_broadcast_shape(const mg_array *a, const mg_array *b, ssize_t *shape)
{
    int ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    for (int i = 0; i < ndim; i++) {
        int ia = i - (ndim - a->ndim), ib = i - (ndim - b->ndim);
        ssize_t da = ia >= 0 ? a->shape[ia] : 1, db = ib >= 0 ? b->shape[ib] : 1;
        if (da != db && da != 1 && db != 1) {
            VALUE sa = rb_ary_new(), sb = rb_ary_new();
            for (int k = 0; k < a->ndim; k++) rb_ary_push(sa, LONG2NUM(a->shape[k]));
            for (int k = 0; k < b->ndim; k++) rb_ary_push(sb, LONG2NUM(b->shape[k]));
            rb_raise(rb_eArgError, "shapes %" PRIsVALUE " and %" PRIsVALUE " don't broadcast", rb_inspect(sa), rb_inspect(sb));
        }
        shape[i] = da == 1 ? db : da;
    }
    return ndim;
}

void mg_iterate(int nin, mg_array **ins, mg_array *out, mg_loop fn, const void *aux)
{
    if (out->size == 0) return;

    int nd = out->ndim;
    ssize_t shape[MG_MAXDIM];
    ssize_t st[MG_MAXIN + 1][MG_MAXDIM]; /* byte strides; [nin] is out's */
    char *base[MG_MAXIN + 1];

    for (int k = 0; k < nin; k++) {
        mg_array *a = ins[k];
        ssize_t isz = (ssize_t)mg_itemsize(a->dtype);
        if (a->ndim > nd) rb_raise(rb_eArgError, "an operand has more dimensions than the result");
        for (int i = 0; i < nd; i++) {
            int j = i - (nd - a->ndim);
            if (j < 0 || a->shape[j] == 1) {
                st[k][i] = 0;
            } else {
                if (a->shape[j] != out->shape[i]) rb_raise(rb_eArgError, "an operand doesn't broadcast to the result's shape");
                st[k][i] = a->strides[j] * isz;
            }
        }
        base[k] = mg_data(a);
    }
    ssize_t osz = (ssize_t)mg_itemsize(out->dtype);
    for (int i = 0; i < nd; i++) st[nin][i] = out->strides[i] * osz;
    base[nin] = mg_data(out);

    /* Drop size-1 axes, and merge each axis into the next one where every
     * array steps through both as through one. */
    int n = 0;
    for (int i = 0; i < nd; i++) {
        if (out->shape[i] == 1) continue;
        if (n > 0) {
            int merge = 1;
            for (int k = 0; k <= nin && merge; k++) merge = st[k][n - 1] == st[k][i] * out->shape[i];
            if (merge) {
                shape[n - 1] *= out->shape[i];
                for (int k = 0; k <= nin; k++) st[k][n - 1] = st[k][i];
                continue;
            }
        }
        shape[n] = out->shape[i];
        for (int k = 0; k <= nin; k++) st[k][n] = st[k][i];
        n++;
    }

    char *in[MG_MAXIN];
    ssize_t istride[MG_MAXIN];
    if (n == 0) {
        for (int k = 0; k < nin; k++) { in[k] = base[k]; istride[k] = 0; }
        fn(1, in, istride, base[nin], 0, aux);
        return;
    }

    /* The last axis is the inner loop; an index counter walks the others. */
    size_t inner = (size_t)shape[n - 1];
    for (int k = 0; k < nin; k++) istride[k] = st[k][n - 1];
    ssize_t ostride = st[nin][n - 1];
    ssize_t idx[MG_MAXDIM] = {0};
    char *ptr[MG_MAXIN + 1];
    for (int k = 0; k <= nin; k++) ptr[k] = base[k];

    for (;;) {
        for (int k = 0; k < nin; k++) in[k] = ptr[k];
        fn(inner, in, istride, ptr[nin], ostride, aux);

        int d = n - 2;
        for (; d >= 0; d--) {
            if (++idx[d] < shape[d]) {
                for (int k = 0; k <= nin; k++) ptr[k] += st[k][d];
                break;
            }
            idx[d] = 0;
            for (int k = 0; k <= nin; k++) ptr[k] -= st[k][d] * (shape[d] - 1);
        }
        if (d < 0) break;
    }
}

static void copy_loop(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux)
{
    size_t isz = *(const size_t *)aux;
    if (is[0] == (ssize_t)isz && os == (ssize_t)isz) {
        memcpy(out, in[0], n * isz);
        return;
    }
    const char *p = in[0];
    if (isz == 4) {
        for (size_t i = 0; i < n; i++, p += is[0], out += os) *(uint32_t *)out = *(const uint32_t *)p;
    } else {
        for (size_t i = 0; i < n; i++, p += is[0], out += os) *(uint64_t *)out = *(const uint64_t *)p;
    }
}

void mg_copy_into(mg_array *dst, mg_array *src)
{
    if (dst->dtype != src->dtype) rb_raise(rb_eArgError, "copy between dtypes");
    size_t isz = mg_itemsize(dst->dtype);
    mg_iterate(1, &src, dst, copy_loop, &isz);
}

/* The array itself if contiguous, else a contiguous copy. */
VALUE mg_contiguous_copy(VALUE v)
{
    mg_array *a = mg_get(v);
    if (mg_contiguous(a)) return v;
    VALUE c = mg_new(a->dtype, a->ndim, a->shape);
    mg_copy_into(mg_get(c), a);
    RB_GC_GUARD(v);
    return c;
}

/* CPU.contiguous(x): x, or a contiguous copy of a view. */
static VALUE cpu_contiguous(VALUE mod, VALUE x)
{
    return mg_contiguous_copy(x);
}

void mg_init_iter(void)
{
    rb_define_module_function(mg_mCPU, "contiguous", cpu_contiguous, 1);
}
