/* Maurograd::CUDA::Array: views, construction, host conversion. The
 * semantics are Maurograd::CPU::Array's (ext/maurograd_cpu/array.c and
 * shape.c). */
#include "mg_cuda.h"
#include <math.h>
#include <string.h>

static ID id_f32, id_f64, id_i32;

size_t mgc_itemsize(mgc_dtype dtype) { return dtype == MGC_F64 ? 8 : 4; }

mgc_dtype mgc_dtype_from_sym(VALUE sym)
{
    if (SYMBOL_P(sym)) {
        ID id = SYM2ID(sym);
        if (id == id_f32) return MGC_F32;
        if (id == id_f64) return MGC_F64;
        if (id == id_i32) return MGC_I32;
    }
    rb_raise(rb_eArgError, "unknown dtype %" PRIsVALUE " (:f32, :f64 or :i32)", rb_inspect(sym));
    return MGC_F32; /* not reached */
}

VALUE mgc_dtype_sym(mgc_dtype dtype)
{
    return ID2SYM(dtype == MGC_F32 ? id_f32 : dtype == MGC_F64 ? id_f64 : id_i32);
}

/* ---------- the Ruby object ---------- */

static void array_free(void *p)
{
    mgc_storage_release(((mgc_array *)p)->storage);
    ruby_xfree(p);
}

static size_t array_memsize(const void *p) { return sizeof(mgc_array); }

/* (Write barrier protected, having no references to Ruby objects: so that
 * minor collections needn't mark every old array.) */
static const rb_data_type_t array_type = {
    "Maurograd::CUDA::Array",
    { NULL, array_free, array_memsize },
    NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY | RUBY_TYPED_WB_PROTECTED
};

mgc_array *mgc_get(VALUE v)
{
    if (!rb_typeddata_is_kind_of(v, &array_type))
        rb_raise(rb_eTypeError, "expected a Maurograd::CUDA::Array, got %" PRIsVALUE, rb_obj_class(v));
    mgc_array *a = RTYPEDDATA_DATA(v);
    if (!a->storage) rb_raise(mgc_eError, "this array was released: the plan that made it was done with it");
    return a;
}

void mgc_release(VALUE v)
{
    if (!rb_typeddata_is_kind_of(v, &array_type)) return;
    mgc_array *a = RTYPEDDATA_DATA(v);
    mgc_storage *s = a->storage;
    a->storage = NULL;
    mgc_storage_release(s);
}

/* CUDA.release(*arrays): frees their memory now, or once no view shares
 * it, without waiting for the garbage collector. They can't be used any
 * more: doing so raises CUDA::Error. */
static VALUE cuda_release(int argc, VALUE *argv, VALUE mod)
{
    for (int i = 0; i < argc; i++) mgc_release(argv[i]);
    return Qnil;
}

/* An array with no storage yet, its shape checked. */
static VALUE array_alloc(mgc_dtype dtype, int ndim, const ssize_t *shape)
{
    mgc_array *a;
    VALUE v = TypedData_Make_Struct(mgc_cArray, mgc_array, &array_type, a);
    a->dtype = dtype;
    a->ndim = ndim;
    a->size = 1;
    for (int i = 0; i < ndim; i++) {
        a->shape[i] = shape[i];
        a->size *= (size_t)shape[i];
    }
    return v;
}

static void contiguous_strides(int ndim, const ssize_t *shape, ssize_t *strides)
{
    ssize_t s = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        strides[i] = s;
        s *= shape[i];
    }
}

VALUE mgc_new(mgc_dtype dtype, int ndim, const ssize_t *shape)
{
    VALUE v = array_alloc(dtype, ndim, shape);
    mgc_array *a = RTYPEDDATA_DATA(v);
    contiguous_strides(ndim, shape, a->strides);
    a->storage = mgc_storage_new(a->size * mgc_itemsize(dtype));
    return v;
}

static VALUE view(VALUE src, int ndim, const ssize_t *shape, const ssize_t *strides, ssize_t offset)
{
    mgc_array *s = mgc_get(src);
    VALUE v = array_alloc(s->dtype, ndim, shape);
    mgc_array *a = RTYPEDDATA_DATA(v);
    for (int i = 0; i < ndim; i++) a->strides[i] = strides[i];
    a->offset = offset;
    a->storage = s->storage;
    s->storage->refcount++;
    RB_GC_GUARD(src);
    return v;
}

CUdeviceptr mgc_data(const mgc_array *a)
{
    return a->storage->ptr + (CUdeviceptr)(a->offset * (ssize_t)mgc_itemsize(a->dtype));
}

int mgc_contiguous(const mgc_array *a)
{
    ssize_t s = 1;
    for (int i = a->ndim - 1; i >= 0; i--) {
        if (a->shape[i] != 1 && a->strides[i] != s) return 0;
        s *= a->shape[i];
    }
    return 1;
}

int mgc_parse_shape(VALUE ary, ssize_t *shape)
{
    Check_Type(ary, T_ARRAY);
    long n = RARRAY_LEN(ary);
    if (n > MGC_MAXDIM) rb_raise(rb_eArgError, "arrays have at most %d dimensions, got %ld", MGC_MAXDIM, n);
    for (long i = 0; i < n; i++) {
        long d = NUM2LONG(rb_ary_entry(ary, i));
        if (d < 0) rb_raise(rb_eArgError, "negative dimension %ld", d);
        shape[i] = d;
    }
    return (int)n;
}

/* ---------- construction ---------- */

void mgc_fill(const mgc_array *a, const void *bytes)
{
    if (a->size == 0) return;
    uint32_t w[2];
    CUdeviceptr p = mgc_data(a);
    if (mgc_itemsize(a->dtype) == 4) {
        memcpy(w, bytes, 4);
        mgc_check(cuMemsetD32Async(p, w[0], a->size, mgc_stream()), "filling an array");
        return;
    }
    memcpy(w, bytes, 8);
    if (w[0] == w[1]) {
        mgc_check(cuMemsetD32Async(p, w[0], a->size * 2, mgc_stream()), "filling an array");
        return;
    }
    /* Each half of the elements as a column of words 8 bytes apart. */
    for (int half = 0; half < 2; half++)
        mgc_check(cuMemsetD2D32Async(p + 4 * half, 8, w[half], 1, a->size, mgc_stream()), "filling an array");
}

/* CUDA.full(shape, value, dtype) */
static VALUE cuda_full(VALUE mod, VALUE vshape, VALUE value, VALUE vdtype)
{
    ssize_t shape[MGC_MAXDIM];
    int ndim = mgc_parse_shape(vshape, shape);
    mgc_dtype dtype = mgc_dtype_from_sym(vdtype);
    char bytes[8];
    double d = NUM2DBL(value);
    if (dtype == MGC_F32) {
        float f = (float)d;
        memcpy(bytes, &f, 4);
    } else if (dtype == MGC_F64) {
        memcpy(bytes, &d, 8);
    } else {
        if (d != floor(d) || d < INT32_MIN || d > INT32_MAX) rb_raise(rb_eArgError, "%g is not an i32 value", d);
        int32_t i = (int32_t)d;
        memcpy(bytes, &i, 4);
    }
    VALUE v = mgc_new(dtype, ndim, shape);
    mgc_fill(mgc_get(v), bytes);
    return v;
}

/* CUDA.from_binary(string, dtype, shape): the native-endian bytes of a
 * contiguous array, copied to the GPU. */
static VALUE cuda_from_binary(VALUE mod, VALUE str, VALUE vdtype, VALUE vshape)
{
    StringValue(str);
    ssize_t shape[MGC_MAXDIM];
    int ndim = mgc_parse_shape(vshape, shape);
    VALUE v = mgc_new(mgc_dtype_from_sym(vdtype), ndim, shape);
    mgc_array *a = mgc_get(v);
    size_t nbytes = a->size * mgc_itemsize(a->dtype);
    if ((size_t)RSTRING_LEN(str) != nbytes)
        rb_raise(rb_eArgError, "from_binary: %lu bytes expected for this shape and dtype, got %ld", (unsigned long)nbytes, (long)RSTRING_LEN(str));
    if (nbytes) {
        /* Through the stream, as the block may still be in use by kernels
         * queued before; then waiting, as the string is Ruby's to change. */
        str = rb_str_new_frozen(str);
        mgc_check(cuMemcpyHtoDAsync(mgc_data(a), RSTRING_PTR(str), nbytes, mgc_stream()), "copying to the GPU");
        mgc_sync();
    }
    RB_GC_GUARD(str);
    return v;
}

/* ---------- Array methods ---------- */

static VALUE longs(const ssize_t *values, int n)
{
    VALUE ary = rb_ary_new_capa(n);
    for (int i = 0; i < n; i++) rb_ary_push(ary, LONG2NUM(values[i]));
    return ary;
}

static VALUE array_shape(VALUE self) { mgc_array *a = mgc_get(self); return longs(a->shape, a->ndim); }
static VALUE array_strides(VALUE self) { mgc_array *a = mgc_get(self); return longs(a->strides, a->ndim); }
static VALUE array_ndim(VALUE self) { return INT2NUM(mgc_get(self)->ndim); }
static VALUE array_size(VALUE self) { return SIZET2NUM(mgc_get(self)->size); }
static VALUE array_dtype(VALUE self) { return mgc_dtype_sym(mgc_get(self)->dtype); }
static VALUE array_contiguous_p(VALUE self) { return mgc_contiguous(mgc_get(self)) ? Qtrue : Qfalse; }

/* The bytes of a contiguous array, once the GPU has computed them. */
static VALUE array_to_binary(VALUE self)
{
    mgc_array *a = mgc_get(self);
    if (!mgc_contiguous(a)) rb_raise(rb_eArgError, "to_binary needs a contiguous array");
    size_t nbytes = a->size * mgc_itemsize(a->dtype);
    VALUE str = rb_str_new(NULL, (long)nbytes);
    if (nbytes) {
        mgc_enter();
        mgc_check(cuMemcpyDtoHAsync(RSTRING_PTR(str), mgc_data(a), nbytes, mgc_stream()), "copying from the GPU");
        mgc_sync();
    }
    RB_GC_GUARD(str);
    RB_GC_GUARD(self);
    return str;
}

/* ---------- views ---------- */

/* CUDA.reshape(x, shape): a view; x must be contiguous. */
static VALUE cuda_reshape(VALUE mod, VALUE vx, VALUE vshape)
{
    mgc_array *x = mgc_get(vx);
    ssize_t shape[MGC_MAXDIM], strides[MGC_MAXDIM];
    int ndim = mgc_parse_shape(vshape, shape);
    size_t size = 1;
    for (int i = 0; i < ndim; i++) size *= (size_t)shape[i];
    if (size != x->size) rb_raise(rb_eArgError, "reshape: %lu elements can't take shape %" PRIsVALUE, (unsigned long)x->size, rb_inspect(vshape));
    if (!mgc_contiguous(x)) rb_raise(rb_eArgError, "reshape needs a contiguous array");
    contiguous_strides(ndim, shape, strides);
    return view(vx, ndim, shape, strides, x->offset);
}

/* CUDA.transpose(x, perm): a view with the axes permuted. */
static VALUE cuda_transpose(VALUE mod, VALUE vx, VALUE vperm)
{
    mgc_array *x = mgc_get(vx);
    Check_Type(vperm, T_ARRAY);
    if (RARRAY_LEN(vperm) != x->ndim) rb_raise(rb_eArgError, "transpose: perm %" PRIsVALUE " for rank %d", rb_inspect(vperm), x->ndim);
    ssize_t shape[MGC_MAXDIM], strides[MGC_MAXDIM];
    int seen[MGC_MAXDIM] = {0};
    for (int i = 0; i < x->ndim; i++) {
        long axis = NUM2LONG(rb_ary_entry(vperm, i));
        if (axis < 0 || axis >= x->ndim || seen[axis]) rb_raise(rb_eArgError, "transpose: perm %" PRIsVALUE " is not a permutation", rb_inspect(vperm));
        seen[axis] = 1;
        shape[i] = x->shape[axis];
        strides[i] = x->strides[axis];
    }
    return view(vx, x->ndim, shape, strides, x->offset);
}

/* CUDA.diagonal(x): a view of a square matrix's diagonal. */
static VALUE cuda_diagonal(VALUE mod, VALUE vx)
{
    mgc_array *x = mgc_get(vx);
    if (x->ndim != 2 || x->shape[0] != x->shape[1]) rb_raise(rb_eArgError, "diagonal needs a square matrix");
    ssize_t strides[1] = { x->strides[0] + x->strides[1] };
    return view(vx, 1, x->shape, strides, x->offset);
}

/* CUDA.broadcast_to(x, shape): a view, stride 0 along broadcast axes. */
static VALUE cuda_broadcast_to(VALUE mod, VALUE vx, VALUE vshape)
{
    mgc_array *x = mgc_get(vx);
    ssize_t shape[MGC_MAXDIM], strides[MGC_MAXDIM];
    int ndim = mgc_parse_shape(vshape, shape);
    if (ndim < x->ndim) rb_raise(rb_eArgError, "broadcast_to: rank %d can't broadcast to %" PRIsVALUE, x->ndim, rb_inspect(vshape));
    for (int i = 0; i < ndim; i++) {
        int j = i - (ndim - x->ndim);
        if (j < 0 || (x->shape[j] == 1 && shape[i] != 1)) strides[i] = 0;
        else if (x->shape[j] == shape[i]) strides[i] = x->strides[j];
        else rb_raise(rb_eArgError, "broadcast_to: can't broadcast axis %d of size %ld to %ld", j, (long)x->shape[j], (long)shape[i]);
    }
    return view(vx, ndim, shape, strides, x->offset);
}

/* CUDA.slice(x, axis, start, stop): elements start...stop along axis, a
 * view. */
static VALUE cuda_slice(VALUE mod, VALUE vx, VALUE vaxis, VALUE vstart, VALUE vstop)
{
    mgc_array *x = mgc_get(vx);
    long axis = NUM2LONG(vaxis), start = NUM2LONG(vstart), stop = NUM2LONG(vstop);
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) rb_raise(rb_eArgError, "axis %ld is out of range for rank %d", NUM2LONG(vaxis), x->ndim);
    if (start < 0 || stop < start || stop > x->shape[axis])
        rb_raise(rb_eArgError, "slice: %ld...%ld is out of range for axis %ld of size %ld", start, stop, axis, (long)x->shape[axis]);
    ssize_t shape[MGC_MAXDIM];
    for (int i = 0; i < x->ndim; i++) shape[i] = x->shape[i];
    shape[axis] = stop - start;
    return view(vx, x->ndim, shape, x->strides, x->offset + start * x->strides[axis]);
}

void mgc_init_array(void)
{
    id_f32 = rb_intern("f32");
    id_f64 = rb_intern("f64");
    id_i32 = rb_intern("i32");

    rb_undef_alloc_func(mgc_cArray);
    rb_define_method(mgc_cArray, "shape", array_shape, 0);
    rb_define_method(mgc_cArray, "strides", array_strides, 0);
    rb_define_method(mgc_cArray, "ndim", array_ndim, 0);
    rb_define_method(mgc_cArray, "size", array_size, 0);
    rb_define_method(mgc_cArray, "dtype", array_dtype, 0);
    rb_define_method(mgc_cArray, "contiguous?", array_contiguous_p, 0);
    rb_define_method(mgc_cArray, "to_binary", array_to_binary, 0);

    rb_define_module_function(mgc_mCUDA, "release", cuda_release, -1);
    rb_define_module_function(mgc_mCUDA, "full", cuda_full, 3);
    rb_define_module_function(mgc_mCUDA, "from_binary", cuda_from_binary, 3);
    rb_define_module_function(mgc_mCUDA, "reshape", cuda_reshape, 2);
    rb_define_module_function(mgc_mCUDA, "transpose", cuda_transpose, 2);
    rb_define_module_function(mgc_mCUDA, "diagonal", cuda_diagonal, 1);
    rb_define_module_function(mgc_mCUDA, "broadcast_to", cuda_broadcast_to, 2);
    rb_define_module_function(mgc_mCUDA, "slice", cuda_slice, 4);
}
