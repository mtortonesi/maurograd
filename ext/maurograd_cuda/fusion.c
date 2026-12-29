/* Running a fused kernel (lib/maurograd/cuda/fusion.rb): a few launches in
 * a row, planned when the kernel is built.
 *
 * Shapes and layouts are known by then, so everything the launches take is
 * packed once, in Ruby, but for the addresses of the arrays, which are
 * filled in at each call. */
#include "mg_cuda.h"
#include <string.h>

#define MAXARGS 4096 /* bytes a kernel takes, on any driver */

static VALUE cFusion;

typedef struct {
    mgc_dtype dtype;
    int ndim;
    ssize_t shape[MGC_MAXDIM], strides[MGC_MAXDIM]; /* strides: inputs' */
} array_spec;

typedef struct {
    CUfunction function;
    size_t threads, nbytes; /* nbytes: of args */
    int npointers;
    int *slots;       /* the array of each pointer: inputs, then outputs, then temporaries */
    int64_t *offsets; /* from the array's first element, in bytes */
    uint64_t *args;   /* the pointers' places, then the rest */
} launch_spec;

typedef struct {
    int nin, nout, narrays; /* narrays: with the temporaries */
    long nlaunches;
    array_spec *arrays;
    launch_spec *launches;
} fusion;

static void fusion_free(void *p)
{
    fusion *f = p;
    for (long i = 0; i < f->nlaunches; i++) {
        xfree(f->launches[i].slots);
        xfree(f->launches[i].offsets);
        xfree(f->launches[i].args);
    }
    xfree(f->launches);
    xfree(f->arrays);
    xfree(f);
}

static size_t fusion_memsize(const void *p)
{
    const fusion *f = p;
    size_t n = sizeof(fusion) + (size_t)f->narrays * sizeof(array_spec) + (size_t)f->nlaunches * sizeof(launch_spec);
    for (long i = 0; i < f->nlaunches; i++) n += f->launches[i].nbytes + (size_t)f->launches[i].npointers * 12;
    return n;
}

static const rb_data_type_t fusion_type = { "Maurograd::CUDA::Fusion", { NULL, fusion_free, fusion_memsize }, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY };

static VALUE fusion_alloc(VALUE klass)
{
    fusion *f;
    return TypedData_Make_Struct(klass, fusion, &fusion_type, f);
}

/* [dtype, shape] or [dtype, shape, strides] */
static void parse_array(VALUE spec, int with_strides, array_spec *a)
{
    Check_Type(spec, T_ARRAY);
    a->dtype = mgc_dtype_from_sym(rb_ary_entry(spec, 0));
    a->ndim = mgc_parse_shape(rb_ary_entry(spec, 1), a->shape);
    if (!with_strides) return;
    VALUE strides = rb_ary_entry(spec, 2);
    Check_Type(strides, T_ARRAY);
    if (RARRAY_LEN(strides) != a->ndim) rb_raise(rb_eArgError, "strides don't fit the shape");
    for (int i = 0; i < a->ndim; i++) a->strides[i] = NUM2SSIZET(rb_ary_entry(strides, i));
}

/* Fusion.new(inputs, outputs, temporaries, launches): inputs as [dtype,
 * shape, strides], outputs and temporaries as [dtype, shape], launches as
 * [function, threads, pointers, rest], a pointer as [the array's index
 * among all of them, offset in bytes], and rest the bytes of what the
 * kernel takes after its pointers. */
static VALUE fusion_initialize(VALUE self, VALUE inputs, VALUE outputs, VALUE temporaries, VALUE launches)
{
    fusion *f = rb_check_typeddata(self, &fusion_type);
    if (f->arrays) rb_raise(rb_eArgError, "already initialized");
    VALUE all[] = { inputs, outputs, temporaries };
    int counts[3];
    for (int i = 0; i < 3; i++) {
        Check_Type(all[i], T_ARRAY);
        counts[i] = (int)RARRAY_LEN(all[i]);
    }
    Check_Type(launches, T_ARRAY);
    long nlaunches = RARRAY_LEN(launches);
    f->nin = counts[0];
    f->nout = counts[1];
    f->arrays = ZALLOC_N(array_spec, counts[0] + counts[1] + counts[2] + 1);
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < counts[i]; k++) parse_array(rb_ary_entry(all[i], k), i == 0, &f->arrays[f->narrays++]);

    f->launches = ZALLOC_N(launch_spec, nlaunches + 1);
    for (long i = 0; i < nlaunches; i++) {
        VALUE spec = rb_ary_entry(launches, i);
        Check_Type(spec, T_ARRAY);
        VALUE pointers = rb_ary_entry(spec, 2), rest = rb_ary_entry(spec, 3);
        Check_Type(pointers, T_ARRAY);
        StringValue(rest);
        launch_spec *l = &f->launches[f->nlaunches++];
        l->function = mgc_function_handle(rb_ary_entry(spec, 0));
        l->threads = NUM2SIZET(rb_ary_entry(spec, 1));
        long np = RARRAY_LEN(pointers);
        size_t nbytes = (size_t)np * 8 + (size_t)RSTRING_LEN(rest);
        if (nbytes > MAXARGS) rb_raise(rb_eArgError, "a kernel takes at most %d bytes of arguments, not %lu", MAXARGS, (unsigned long)nbytes);
        l->slots = ALLOC_N(int, np + 1);
        l->offsets = ALLOC_N(int64_t, np + 1);
        l->args = ZALLOC_N(uint64_t, nbytes / 8 + 1);
        l->nbytes = nbytes;
        l->npointers = (int)np;
        for (long k = 0; k < np; k++) {
            VALUE p = rb_ary_entry(pointers, k);
            Check_Type(p, T_ARRAY);
            l->slots[k] = NUM2INT(rb_ary_entry(p, 0));
            l->offsets[k] = NUM2LL(rb_ary_entry(p, 1));
            if (l->slots[k] < 0 || l->slots[k] >= f->narrays) rb_raise(rb_eArgError, "no array %d", l->slots[k]);
        }
        memcpy(l->args + np, RSTRING_PTR(rest), (size_t)RSTRING_LEN(rest));
    }
    return self;
}

static int accepts(const fusion *f, VALUE arrays)
{
    Check_Type(arrays, T_ARRAY);
    if (RARRAY_LEN(arrays) != f->nin) return 0;
    for (int k = 0; k < f->nin; k++) {
        const mgc_array *x = mgc_get(rb_ary_entry(arrays, k));
        const array_spec *a = &f->arrays[k];
        if (x->dtype != a->dtype || x->ndim != a->ndim) return 0;
        for (int i = 0; i < a->ndim; i++)
            if (x->shape[i] != a->shape[i] || (x->shape[i] > 1 && x->strides[i] != a->strides[i])) return 0;
    }
    return 1;
}

/* Fusion#accepts?(arrays): whether they have the dtypes, shapes and
 * strides (along axes longer than 1) the launches were planned for. */
static VALUE fusion_accepts(VALUE self, VALUE arrays)
{
    return accepts(rb_check_typeddata(self, &fusion_type), arrays) ? Qtrue : Qfalse;
}

/* Fusion#call(arrays): the outputs, fresh arrays, or nil, nothing
 * launched, for arrays it doesn't accept. */
static VALUE fusion_call(VALUE self, VALUE arrays)
{
    const fusion *f = rb_check_typeddata(self, &fusion_type);
    if (!accepts(f, arrays)) return Qnil;
    mgc_enter();
    VALUE tmp, outputs = rb_ary_new_capa(f->nout), temporaries = rb_ary_new();
    CUdeviceptr *data = ALLOCV_N(CUdeviceptr, tmp, f->narrays + 1);
    for (int k = 0; k < f->narrays; k++) {
        VALUE v;
        if (k < f->nin) {
            v = rb_ary_entry(arrays, k);
        } else {
            v = mgc_new(f->arrays[k].dtype, f->arrays[k].ndim, f->arrays[k].shape);
            rb_ary_push(k < f->nin + f->nout ? outputs : temporaries, v);
        }
        data[k] = mgc_data(mgc_get(v));
    }
    uint64_t args[MAXARGS / 8];
    for (long i = 0; i < f->nlaunches; i++) {
        const launch_spec *l = &f->launches[i];
        memcpy(args, l->args, l->nbytes);
        for (int k = 0; k < l->npointers; k++) args[k] = data[l->slots[k]] + (CUdeviceptr)l->offsets[k];
        mgc_launch(l->function, l->threads, args, l->nbytes);
    }
    ALLOCV_END(tmp);
    for (long i = 0; i < RARRAY_LEN(temporaries); i++) mgc_release(rb_ary_entry(temporaries, i));
    RB_GC_GUARD(arrays);
    RB_GC_GUARD(temporaries);
    RB_GC_GUARD(self);
    return outputs;
}

void mgc_init_fusion(void)
{
    cFusion = rb_define_class_under(mgc_mCUDA, "Fusion", rb_cObject);
    rb_define_alloc_func(cFusion, fusion_alloc);
    rb_define_const(cFusion, "MAX_ARGUMENTS", INT2FIX(MAXARGS));
    rb_define_const(cFusion, "CHUNK", INT2FIX(MGC_CHUNK));
    rb_define_method(cFusion, "initialize", fusion_initialize, 4);
    rb_define_method(cFusion, "accepts?", fusion_accepts, 1);
    rb_define_method(cFusion, "call", fusion_call, 1);
}
