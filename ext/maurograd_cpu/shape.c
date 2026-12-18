/* Shape kernels: views (reshape of contiguous data, transpose,
 * broadcast_to, slice) and copies (pad, concat, take, one_hot). */
#include "mg_cpu.h"
#include <string.h>

static long axis_arg(const mg_array *x, VALUE vaxis)
{
    long axis = NUM2LONG(vaxis);
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) rb_raise(rb_eArgError, "axis %ld is out of range for rank %d", NUM2LONG(vaxis), x->ndim);
    return axis;
}

/* CPU.reshape(x, shape): a view of contiguous data, else of a copy. */
static VALUE cpu_reshape(VALUE mod, VALUE vx, VALUE vshape)
{
    mg_array *x = mg_get(vx);
    ssize_t shape[MG_MAXDIM], strides[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    size_t size = 1;
    for (int i = 0; i < ndim; i++) size *= (size_t)shape[i];
    if (size != x->size) rb_raise(rb_eArgError, "reshape: %lu elements can't take shape %" PRIsVALUE, (unsigned long)x->size, rb_inspect(vshape));
    VALUE vc = mg_contiguous_copy(vx);
    mg_contiguous_strides(ndim, shape, strides);
    VALUE vy = mg_view(vc, ndim, shape, strides, mg_get(vc)->offset);
    RB_GC_GUARD(vc);
    return vy;
}

/* CPU.transpose(x, perm): a view with the axes permuted. */
static VALUE cpu_transpose(VALUE mod, VALUE vx, VALUE vperm)
{
    mg_array *x = mg_get(vx);
    Check_Type(vperm, T_ARRAY);
    if (RARRAY_LEN(vperm) != x->ndim) rb_raise(rb_eArgError, "transpose: perm %" PRIsVALUE " for rank %d", rb_inspect(vperm), x->ndim);
    ssize_t shape[MG_MAXDIM], strides[MG_MAXDIM];
    int seen[MG_MAXDIM] = {0};
    for (int i = 0; i < x->ndim; i++) {
        long axis = NUM2LONG(rb_ary_entry(vperm, i));
        if (axis < 0 || axis >= x->ndim || seen[axis]) rb_raise(rb_eArgError, "transpose: perm %" PRIsVALUE " is not a permutation", rb_inspect(vperm));
        seen[axis] = 1;
        shape[i] = x->shape[axis];
        strides[i] = x->strides[axis];
    }
    return mg_view(vx, x->ndim, shape, strides, x->offset);
}

/* CPU.broadcast_to(x, shape): a view, stride 0 along broadcast axes. */
static VALUE cpu_broadcast_to(VALUE mod, VALUE vx, VALUE vshape)
{
    mg_array *x = mg_get(vx);
    ssize_t shape[MG_MAXDIM], strides[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    if (ndim < x->ndim) rb_raise(rb_eArgError, "broadcast_to: rank %d can't broadcast to %" PRIsVALUE, x->ndim, rb_inspect(vshape));
    for (int i = 0; i < ndim; i++) {
        int j = i - (ndim - x->ndim);
        if (j < 0) { strides[i] = 0; continue; }
        if (x->shape[j] == shape[i]) strides[i] = x->strides[j];
        else if (x->shape[j] == 1) strides[i] = 0;
        else rb_raise(rb_eArgError, "broadcast_to: can't broadcast axis %d of size %ld to %ld", j, (long)x->shape[j], (long)shape[i]);
    }
    return mg_view(vx, ndim, shape, strides, x->offset);
}

/* CPU.slice(x, axis, start, stop): elements start...stop along axis, a
 * view. */
static VALUE cpu_slice(VALUE mod, VALUE vx, VALUE vaxis, VALUE vstart, VALUE vstop)
{
    mg_array *x = mg_get(vx);
    long axis = axis_arg(x, vaxis), start = NUM2LONG(vstart), stop = NUM2LONG(vstop);
    if (start < 0 || stop < start || stop > x->shape[axis])
        rb_raise(rb_eArgError, "slice: %ld...%ld is out of range for axis %ld of size %ld", start, stop, axis, (long)x->shape[axis]);
    ssize_t shape[MG_MAXDIM];
    for (int i = 0; i < x->ndim; i++) shape[i] = x->shape[i];
    shape[axis] = stop - start;
    return mg_view(vx, x->ndim, shape, x->strides, x->offset + start * x->strides[axis]);
}

/* A view of dst's part start...start+len along axis. */
static mg_array part(const mg_array *dst, long axis, ssize_t start, ssize_t len)
{
    mg_array v = *dst;
    v.shape[axis] = len;
    v.offset += start * dst->strides[axis];
    v.size = 1;
    for (int i = 0; i < v.ndim; i++) v.size *= (size_t)v.shape[i];
    return v;
}

/* CPU.pad(x, axis, before, after): zeros added before and after along
 * axis. */
static VALUE cpu_pad(VALUE mod, VALUE vx, VALUE vaxis, VALUE vbefore, VALUE vafter)
{
    mg_array *x = mg_get(vx);
    long axis = axis_arg(x, vaxis), before = NUM2LONG(vbefore), after = NUM2LONG(vafter);
    if (before < 0 || after < 0) rb_raise(rb_eArgError, "pad: before and after must be >= 0");
    ssize_t shape[MG_MAXDIM];
    for (int i = 0; i < x->ndim; i++) shape[i] = x->shape[i];
    shape[axis] += before + after;
    VALUE vy = mg_new_zeroed(x->dtype, x->ndim, shape);
    mg_array dst = part(mg_get(vy), axis, before, x->shape[axis]);
    mg_copy_into(&dst, x);
    RB_GC_GUARD(vx);
    return vy;
}

/* CPU.concat(xs, axis): the arrays joined along axis. */
static VALUE cpu_concat(VALUE mod, VALUE vxs, VALUE vaxis)
{
    Check_Type(vxs, T_ARRAY);
    long n = RARRAY_LEN(vxs);
    if (n == 0) rb_raise(rb_eArgError, "concat: no arrays");
    mg_array *first = mg_get(rb_ary_entry(vxs, 0));
    long axis = axis_arg(first, vaxis);
    ssize_t shape[MG_MAXDIM];
    for (int i = 0; i < first->ndim; i++) shape[i] = first->shape[i];
    shape[axis] = 0;
    for (long k = 0; k < n; k++) {
        mg_array *x = mg_get(rb_ary_entry(vxs, k));
        if (x->dtype != first->dtype || x->ndim != first->ndim) rb_raise(rb_eArgError, "concat: arrays differ in dtype or rank");
        for (int i = 0; i < x->ndim; i++)
            if (i != axis && x->shape[i] != first->shape[i]) rb_raise(rb_eArgError, "concat: shapes differ off axis %ld", axis);
        shape[axis] += x->shape[axis];
    }
    VALUE vy = mg_new(first->dtype, first->ndim, shape);
    ssize_t at = 0;
    for (long k = 0; k < n; k++) {
        mg_array *x = mg_get(rb_ary_entry(vxs, k));
        mg_array dst = part(mg_get(vy), axis, at, x->shape[axis]);
        mg_copy_into(&dst, x);
        at += x->shape[axis];
    }
    RB_GC_GUARD(vxs);
    return vy;
}

/* Index i of an index array (any dtype; floats must be whole). */
static long index_at(const mg_array *idx, const char *p)
{
    switch (idx->dtype) {
    case MG_I32: return *(const int32_t *)p;
    case MG_F32: return (long)*(const float *)p;
    default: return (long)*(const double *)p;
    }
}

/* CPU.take(x, indices): the rows (along axis 0) at indices, a 1-D
 * CPU::Array (any dtype) or a Ruby Array of Integers. */
static VALUE cpu_take(VALUE mod, VALUE vx, VALUE vidx)
{
    if (RB_TYPE_P(vidx, T_ARRAY)) vidx = rb_funcall(mg_mCPU, rb_intern("array"), 2, vidx, ID2SYM(rb_intern("i32")));
    mg_array *x = mg_get(vx), *idx = mg_get(vidx);
    if (x->ndim == 0) rb_raise(rb_eArgError, "take: x needs at least one dimension");
    if (idx->ndim != 1) rb_raise(rb_eArgError, "take: indices must be 1-D");
    VALUE vc = mg_contiguous_copy(vx);
    mg_array *c = mg_get(vc);
    ssize_t shape[MG_MAXDIM];
    for (int i = 0; i < x->ndim; i++) shape[i] = x->shape[i];
    shape[0] = idx->shape[0];
    VALUE vy = mg_new(x->dtype, x->ndim, shape);
    size_t row = mg_itemsize(x->dtype);
    for (int i = 1; i < x->ndim; i++) row *= (size_t)x->shape[i];
    char *dst = mg_data(mg_get(vy));
    const char *src = mg_data(c), *ip = mg_data(idx);
    ssize_t istep = idx->strides[0] * (ssize_t)mg_itemsize(idx->dtype);
    for (ssize_t k = 0; k < idx->shape[0]; k++, ip += istep, dst += row) {
        long i = index_at(idx, ip);
        if (i < 0) i += x->shape[0];
        if (i < 0 || i >= x->shape[0]) rb_raise(rb_eIndexError, "take: index %ld out of range for %ld rows", index_at(idx, ip), (long)x->shape[0]);
        memcpy(dst, src + (size_t)i * row, row);
    }
    RB_GC_GUARD(vc);
    RB_GC_GUARD(vidx);
    return vy;
}

/* CPU.one_hot(indices, num_classes, dtype): indices' shape + [num_classes],
 * 1 at each index. */
static VALUE cpu_one_hot(VALUE mod, VALUE vidx, VALUE vn, VALUE vdtype)
{
    mg_array *idx = mg_get(vidx);
    long n = NUM2LONG(vn);
    mg_dtype dtype = mg_dtype_from_sym(vdtype);
    if (idx->ndim >= MG_MAXDIM) rb_raise(rb_eArgError, "one_hot: indices have too many dimensions");
    ssize_t shape[MG_MAXDIM];
    for (int i = 0; i < idx->ndim; i++) shape[i] = idx->shape[i];
    shape[idx->ndim] = n;
    VALUE vy = mg_new_zeroed(dtype, idx->ndim + 1, shape);
    VALUE vc = mg_contiguous_copy(vidx);
    mg_array *c = mg_get(vc);
    const char *ip = mg_data(c);
    char *y = mg_data(mg_get(vy));
    size_t isz = mg_itemsize(c->dtype), osz = mg_itemsize(dtype);
    for (size_t k = 0; k < c->size; k++, ip += isz) {
        long i = index_at(c, ip);
        if (i < 0 || i >= n) rb_raise(rb_eArgError, "one_hot: index %ld out of range for %ld classes", i, n);
        char *p = y + (k * (size_t)n + (size_t)i) * osz;
        switch (dtype) {
        case MG_F32: *(float *)p = 1.0f; break;
        case MG_F64: *(double *)p = 1.0; break;
        default: *(int32_t *)p = 1; break;
        }
    }
    RB_GC_GUARD(vc);
    return vy;
}

void mg_init_shape(void)
{
    rb_define_module_function(mg_mCPU, "reshape", cpu_reshape, 2);
    rb_define_module_function(mg_mCPU, "transpose", cpu_transpose, 2);
    rb_define_module_function(mg_mCPU, "broadcast_to", cpu_broadcast_to, 2);
    rb_define_module_function(mg_mCPU, "slice", cpu_slice, 4);
    rb_define_module_function(mg_mCPU, "pad", cpu_pad, 4);
    rb_define_module_function(mg_mCPU, "concat", cpu_concat, 2);
    rb_define_module_function(mg_mCPU, "take", cpu_take, 2);
    rb_define_module_function(mg_mCPU, "one_hot", cpu_one_hot, 3);
}
