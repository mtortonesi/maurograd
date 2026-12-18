/* Maurograd::CPU::Array: storage, views, construction, host conversion. */
#include "mg_cpu.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

VALUE mg_mCPU, mg_cArray;

static ID id_f32, id_f64, id_i32;

size_t mg_itemsize(mg_dtype dtype)
{
    return dtype == MG_F64 ? 8 : 4;
}

int mg_is_float(mg_dtype dtype)
{
    return dtype != MG_I32;
}

mg_dtype mg_dtype_from_sym(VALUE sym)
{
    if (SYMBOL_P(sym)) {
        ID id = SYM2ID(sym);
        if (id == id_f32) return MG_F32;
        if (id == id_f64) return MG_F64;
        if (id == id_i32) return MG_I32;
    }
    rb_raise(rb_eArgError, "unknown dtype %" PRIsVALUE " (:f32, :f64 or :i32)", rb_inspect(sym));
    return MG_F32; /* not reached */
}

VALUE mg_dtype_sym(mg_dtype dtype)
{
    switch (dtype) {
    case MG_F32: return ID2SYM(id_f32);
    case MG_F64: return ID2SYM(id_f64);
    default: return ID2SYM(id_i32);
    }
}

/* ---------- storage ---------- */

static mg_storage *storage_new(size_t nbytes)
{
    mg_storage *s = ruby_xmalloc(sizeof(mg_storage));
    void *data = NULL;
    /* 64-byte alignment, for vector loads and BLAS. */
    if (posix_memalign(&data, 64, nbytes ? nbytes : 64) != 0) {
        ruby_xfree(s);
        rb_raise(rb_eNoMemError, "failed to allocate %lu bytes", (unsigned long)nbytes);
    }
    s->refcount = 1;
    s->nbytes = nbytes;
    s->data = data;
    rb_gc_adjust_memory_usage((ssize_t)nbytes);
    return s;
}

static void storage_release(mg_storage *s)
{
    if (s && --s->refcount == 0) {
        rb_gc_adjust_memory_usage(-(ssize_t)s->nbytes);
        free(s->data);
        ruby_xfree(s);
    }
}

/* ---------- the Ruby object ---------- */

static void array_free(void *p)
{
    mg_array *a = p;
    storage_release(a->storage);
    ruby_xfree(a);
}

static size_t array_memsize(const void *p)
{
    return sizeof(mg_array);
}

const rb_data_type_t mg_array_type = {
    "Maurograd::CPU::Array",
    { NULL, array_free, array_memsize },
    NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

int mg_is_array(VALUE v)
{
    return rb_typeddata_is_kind_of(v, &mg_array_type);
}

mg_array *mg_get(VALUE v)
{
    if (!mg_is_array(v))
        rb_raise(rb_eTypeError, "expected a Maurograd::CPU::Array, got %" PRIsVALUE, rb_obj_class(v));
    return RTYPEDDATA_DATA(v);
}

void mg_contiguous_strides(int ndim, const ssize_t *shape, ssize_t *strides)
{
    ssize_t s = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        strides[i] = s;
        s *= shape[i];
    }
}

static size_t shape_size(int ndim, const ssize_t *shape)
{
    size_t n = 1;
    for (int i = 0; i < ndim; i++) n *= (size_t)shape[i];
    return n;
}

static VALUE wrap(mg_array *a)
{
    return TypedData_Wrap_Struct(mg_cArray, &mg_array_type, a);
}

static mg_array *array_struct(mg_dtype dtype, int ndim, const ssize_t *shape)
{
    if (ndim < 0 || ndim > MG_MAXDIM) rb_raise(rb_eArgError, "arrays have at most %d dimensions, got %d", MG_MAXDIM, ndim);
    mg_array *a = ruby_xcalloc(1, sizeof(mg_array));
    a->dtype = dtype;
    a->ndim = ndim;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            ruby_xfree(a);
            rb_raise(rb_eArgError, "negative dimension %ld", (long)shape[i]);
        }
        a->shape[i] = shape[i];
    }
    a->size = shape_size(ndim, shape);
    return a;
}

VALUE mg_new(mg_dtype dtype, int ndim, const ssize_t *shape)
{
    mg_array *a = array_struct(dtype, ndim, shape);
    mg_contiguous_strides(ndim, shape, a->strides);
    VALUE v = wrap(a);
    a->storage = storage_new(a->size * mg_itemsize(dtype));
    return v;
}

VALUE mg_new_zeroed(mg_dtype dtype, int ndim, const ssize_t *shape)
{
    VALUE v = mg_new(dtype, ndim, shape);
    mg_array *a = mg_get(v);
    memset(a->storage->data, 0, a->size * mg_itemsize(dtype));
    return v;
}

VALUE mg_view(VALUE src, int ndim, const ssize_t *shape, const ssize_t *strides, ssize_t offset)
{
    mg_array *s = mg_get(src);
    mg_array *a = array_struct(s->dtype, ndim, shape);
    for (int i = 0; i < ndim; i++) a->strides[i] = strides[i];
    a->offset = offset;
    VALUE v = wrap(a);
    a->storage = s->storage;
    s->storage->refcount++;
    RB_GC_GUARD(src);
    return v;
}

void *mg_data(const mg_array *a)
{
    return (char *)a->storage->data + a->offset * (ssize_t)mg_itemsize(a->dtype);
}

int mg_contiguous(const mg_array *a)
{
    ssize_t s = 1;
    for (int i = a->ndim - 1; i >= 0; i--) {
        if (a->shape[i] != 1 && a->strides[i] != s) return 0;
        s *= a->shape[i];
    }
    return 1;
}

int mg_parse_shape(VALUE ary, ssize_t *shape)
{
    Check_Type(ary, T_ARRAY);
    long n = RARRAY_LEN(ary);
    if (n > MG_MAXDIM) rb_raise(rb_eArgError, "arrays have at most %d dimensions, got %ld", MG_MAXDIM, n);
    for (long i = 0; i < n; i++) {
        long d = NUM2LONG(rb_ary_entry(ary, i));
        if (d < 0) rb_raise(rb_eArgError, "negative dimension %ld", d);
        shape[i] = d;
    }
    return (int)n;
}

/* ---------- elements ---------- */

static void store(mg_dtype dtype, void *p, VALUE num)
{
    switch (dtype) {
    case MG_F32: *(float *)p = (float)NUM2DBL(num); break;
    case MG_F64: *(double *)p = NUM2DBL(num); break;
    case MG_I32:
        if (RB_FLOAT_TYPE_P(num)) {
            double d = RFLOAT_VALUE(num);
            if (d != floor(d) || d < INT32_MIN || d > INT32_MAX)
                rb_raise(rb_eArgError, "%g is not an i32 value", d);
            *(int32_t *)p = (int32_t)d;
        } else {
            *(int32_t *)p = NUM2INT(num);
        }
        break;
    }
}

static VALUE load(mg_dtype dtype, const void *p)
{
    switch (dtype) {
    case MG_F32: return DBL2NUM(*(const float *)p);
    case MG_F64: return DBL2NUM(*(const double *)p);
    default: return INT2NUM(*(const int32_t *)p);
    }
}

VALUE mg_scalar(VALUE num, mg_dtype dtype)
{
    if (!RB_INTEGER_TYPE_P(num) && !RB_FLOAT_TYPE_P(num))
        rb_raise(rb_eTypeError, "expected a Maurograd::CPU::Array or a number, got %" PRIsVALUE, rb_obj_class(num));
    VALUE v = mg_new(dtype, 0, NULL);
    store(dtype, mg_get(v)->storage->data, num);
    return v;
}

VALUE mg_operand(VALUE v, mg_dtype like)
{
    return mg_is_array(v) ? v : mg_scalar(v, like);
}

/* ---------- from Ruby values ---------- */

/* The shape of a nested Array, from its first elements. */
static int nested_shape(VALUE obj, ssize_t *shape)
{
    int ndim = 0;
    while (RB_TYPE_P(obj, T_ARRAY)) {
        if (ndim == MG_MAXDIM) rb_raise(rb_eArgError, "arrays have at most %d dimensions", MG_MAXDIM);
        shape[ndim++] = RARRAY_LEN(obj);
        if (RARRAY_LEN(obj) == 0) break;
        obj = rb_ary_entry(obj, 0);
    }
    return ndim;
}

static void fill_nested(VALUE obj, int dim, int ndim, const ssize_t *shape, mg_dtype dtype, char **p)
{
    if (dim == ndim) {
        if (RB_TYPE_P(obj, T_ARRAY)) rb_raise(rb_eArgError, "ragged nested Array: more levels than its first element");
        store(dtype, *p, obj);
        *p += mg_itemsize(dtype);
        return;
    }
    if (!RB_TYPE_P(obj, T_ARRAY) || RARRAY_LEN(obj) != shape[dim])
        rb_raise(rb_eArgError, "ragged nested Array: expected %ld elements at depth %d", (long)shape[dim], dim);
    for (long i = 0; i < shape[dim]; i++) fill_nested(rb_ary_entry(obj, i), dim + 1, ndim, shape, dtype, p);
}

/* CPU.array(obj, dtype): a new array from a Numeric or a nested Array of
 * them. */
static VALUE cpu_array(VALUE mod, VALUE obj, VALUE vdtype)
{
    mg_dtype dtype = mg_dtype_from_sym(vdtype);
    ssize_t shape[MG_MAXDIM];
    int ndim = nested_shape(obj, shape);
    VALUE v = mg_new(dtype, ndim, shape);
    char *p = mg_get(v)->storage->data;
    fill_nested(obj, 0, ndim, shape, dtype, &p);
    return v;
}

/* CPU.zeros(shape, dtype) */
static VALUE cpu_zeros(VALUE mod, VALUE vshape, VALUE vdtype)
{
    ssize_t shape[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    return mg_new_zeroed(mg_dtype_from_sym(vdtype), ndim, shape);
}

/* CPU.full(shape, value, dtype) */
static VALUE cpu_full(VALUE mod, VALUE vshape, VALUE value, VALUE vdtype)
{
    ssize_t shape[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    mg_dtype dtype = mg_dtype_from_sym(vdtype);
    VALUE v = mg_new(dtype, ndim, shape);
    mg_array *a = mg_get(v);
    char buf[8];
    store(dtype, buf, value);
    size_t isz = mg_itemsize(dtype);
    char *p = a->storage->data;
    for (size_t i = 0; i < a->size; i++) memcpy(p + i * isz, buf, isz);
    return v;
}

/* CPU.from_binary(string, dtype, shape): the native-endian bytes of a
 * contiguous array. */
static VALUE cpu_from_binary(VALUE mod, VALUE str, VALUE vdtype, VALUE vshape)
{
    StringValue(str);
    ssize_t shape[MG_MAXDIM];
    int ndim = mg_parse_shape(vshape, shape);
    mg_dtype dtype = mg_dtype_from_sym(vdtype);
    VALUE v = mg_new(dtype, ndim, shape);
    mg_array *a = mg_get(v);
    size_t nbytes = a->size * mg_itemsize(dtype);
    if ((size_t)RSTRING_LEN(str) != nbytes)
        rb_raise(rb_eArgError, "from_binary: %lu bytes expected for this shape and dtype, got %ld", (unsigned long)nbytes, (long)RSTRING_LEN(str));
    memcpy(a->storage->data, RSTRING_PTR(str), nbytes);
    RB_GC_GUARD(str);
    return v;
}

/* ---------- Array methods ---------- */

static VALUE array_shape(VALUE self)
{
    mg_array *a = mg_get(self);
    VALUE ary = rb_ary_new_capa(a->ndim);
    for (int i = 0; i < a->ndim; i++) rb_ary_push(ary, LONG2NUM(a->shape[i]));
    return ary;
}

static VALUE array_ndim(VALUE self) { return INT2NUM(mg_get(self)->ndim); }
static VALUE array_size(VALUE self) { return SIZET2NUM(mg_get(self)->size); }
static VALUE array_dtype(VALUE self) { return mg_dtype_sym(mg_get(self)->dtype); }
static VALUE array_contiguous_p(VALUE self) { return mg_contiguous(mg_get(self)) ? Qtrue : Qfalse; }

static VALUE array_strides(VALUE self)
{
    mg_array *a = mg_get(self);
    VALUE ary = rb_ary_new_capa(a->ndim);
    for (int i = 0; i < a->ndim; i++) rb_ary_push(ary, LONG2NUM(a->strides[i]));
    return ary;
}

static VALUE to_a_rec(const mg_array *a, int dim, const char *p)
{
    if (dim == a->ndim) return load(a->dtype, p);
    VALUE ary = rb_ary_new_capa(a->shape[dim]);
    ssize_t step = a->strides[dim] * (ssize_t)mg_itemsize(a->dtype);
    for (ssize_t i = 0; i < a->shape[dim]; i++) rb_ary_push(ary, to_a_rec(a, dim + 1, p + i * step));
    return ary;
}

/* Nested Arrays of Floats (Integers for i32); a number for a 0-d array. */
static VALUE array_to_a(VALUE self)
{
    mg_array *a = mg_get(self);
    return to_a_rec(a, 0, mg_data(a));
}

static VALUE array_to_binary(VALUE self)
{
    VALUE c = mg_contiguous_copy(self);
    mg_array *a = mg_get(c);
    VALUE str = rb_str_new(mg_data(a), (long)(a->size * mg_itemsize(a->dtype)));
    RB_GC_GUARD(c);
    return str;
}

/* a[i, j, ...]: one element, with an index per axis (negative from the
 * end); a[] of a 0-d array. */
static VALUE array_aref(int argc, VALUE *argv, VALUE self)
{
    mg_array *a = mg_get(self);
    if (argc != a->ndim) rb_raise(rb_eArgError, "%d indices for a %d-dimensional array", argc, a->ndim);
    ssize_t off = 0;
    for (int i = 0; i < argc; i++) {
        long k = NUM2LONG(argv[i]);
        if (k < 0) k += a->shape[i];
        if (k < 0 || k >= a->shape[i]) rb_raise(rb_eIndexError, "index %ld out of range for axis %d of size %ld", NUM2LONG(argv[i]), i, (long)a->shape[i]);
        off += k * a->strides[i];
    }
    return load(a->dtype, (char *)mg_data(a) + off * (ssize_t)mg_itemsize(a->dtype));
}

/* The value of an array with one element. */
static VALUE array_item(VALUE self)
{
    mg_array *a = mg_get(self);
    if (a->size != 1) rb_raise(rb_eArgError, "item needs an array of one element, got %lu", (unsigned long)a->size);
    return load(a->dtype, mg_data(a));
}

/* Whole-array equality: same dtype, shape and values. */
static VALUE array_eq(VALUE self, VALUE other)
{
    if (!mg_is_array(other)) return Qfalse;
    mg_array *a = mg_get(self), *b = mg_get(other);
    if (a->dtype != b->dtype || a->ndim != b->ndim) return Qfalse;
    for (int i = 0; i < a->ndim; i++) if (a->shape[i] != b->shape[i]) return Qfalse;
    VALUE ca = mg_contiguous_copy(self), cb = mg_contiguous_copy(other);
    mg_array *x = mg_get(ca), *y = mg_get(cb);
    size_t n = x->size;
    int eq = 1;
    switch (x->dtype) {
    case MG_F32: { const float *p = mg_data(x), *q = mg_data(y); for (size_t i = 0; i < n && eq; i++) eq = p[i] == q[i]; break; }
    case MG_F64: { const double *p = mg_data(x), *q = mg_data(y); for (size_t i = 0; i < n && eq; i++) eq = p[i] == q[i]; break; }
    default: { const int32_t *p = mg_data(x), *q = mg_data(y); for (size_t i = 0; i < n && eq; i++) eq = p[i] == q[i]; break; }
    }
    RB_GC_GUARD(ca);
    RB_GC_GUARD(cb);
    return eq ? Qtrue : Qfalse;
}

void mg_init_array(void)
{
    id_f32 = rb_intern("f32");
    id_f64 = rb_intern("f64");
    id_i32 = rb_intern("i32");

    rb_undef_alloc_func(mg_cArray);
    rb_define_method(mg_cArray, "shape", array_shape, 0);
    rb_define_method(mg_cArray, "ndim", array_ndim, 0);
    rb_define_method(mg_cArray, "size", array_size, 0);
    rb_define_method(mg_cArray, "dtype", array_dtype, 0);
    rb_define_method(mg_cArray, "contiguous?", array_contiguous_p, 0);
    rb_define_method(mg_cArray, "strides", array_strides, 0);
    rb_define_method(mg_cArray, "to_a", array_to_a, 0);
    rb_define_method(mg_cArray, "to_binary", array_to_binary, 0);
    rb_define_method(mg_cArray, "[]", array_aref, -1);
    rb_define_method(mg_cArray, "item", array_item, 0);
    rb_define_method(mg_cArray, "==", array_eq, 1);

    rb_define_module_function(mg_mCPU, "array", cpu_array, 2);
    rb_define_module_function(mg_mCPU, "zeros", cpu_zeros, 2);
    rb_define_module_function(mg_mCPU, "full", cpu_full, 3);
    rb_define_module_function(mg_mCPU, "from_binary", cpu_from_binary, 3);
}
