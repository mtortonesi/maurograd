/* Generated kernels: Maurograd::CPU::Library, a shared library opened with
 * dlopen, and Maurograd::CPU::Kernel, a function in it, of the signature
 * every generated kernel has:
 *
 *   void kernel(char **buffers, const int64_t *sizes)
 *
 * buffers: the first element of each input, then of each output; sizes:
 * whatever extents the kernel was generated to take. Kernel#call takes the
 * inputs (CPU arrays), allocates the outputs (fresh contiguous arrays, as
 * every kernel writes) and returns them. The kernel trusts its caller for
 * the layouts: the code that generated it checks them, or binds it to them
 * (Kernel#bind, a CPU::BoundKernel, which checks them at every call). */
#include "mg_cpu.h"
#include <dlfcn.h>

#define MG_MAXBUF 256

static VALUE cLibrary, cKernel, cBound, eLoadError;

typedef struct { void *handle; VALUE path; } mg_library;
typedef void (*mg_kernel_fn)(char **buffers, const int64_t *sizes);
typedef struct { mg_kernel_fn fn; VALUE library; VALUE name; } mg_kernel_ref;

static void library_mark(void *p) { rb_gc_mark(((mg_library *)p)->path); }
static void library_free(void *p)
{
    mg_library *l = p;
    if (l->handle) dlclose(l->handle);
    xfree(l);
}
static size_t library_size(const void *p) { return sizeof(mg_library); }
static const rb_data_type_t library_type = {
    "Maurograd::CPU::Library", { library_mark, library_free, library_size }, 0, 0, 0
};

static void kernel_mark(void *p)
{
    mg_kernel_ref *k = p;
    rb_gc_mark(k->library); /* the library stays open while its kernels live */
    rb_gc_mark(k->name);
}
static size_t kernel_size(const void *p) { return sizeof(mg_kernel_ref); }
static const rb_data_type_t kernel_type = {
    "Maurograd::CPU::Kernel", { kernel_mark, RUBY_TYPED_DEFAULT_FREE, kernel_size }, 0, 0, 0
};

static VALUE library_alloc(VALUE klass)
{
    mg_library *l;
    VALUE obj = TypedData_Make_Struct(klass, mg_library, &library_type, l);
    l->path = Qnil;
    return obj;
}

/* Library.open(path): dlopen(path), RTLD_NOW | RTLD_LOCAL. Raises
 * Maurograd::CPU::LoadError with dlerror's message. */
static VALUE library_s_open(VALUE klass, VALUE vpath)
{
    VALUE path = rb_str_new_frozen(rb_get_path(vpath));
    VALUE obj = library_alloc(klass);
    mg_library *l = RTYPEDDATA_DATA(obj);
    l->handle = dlopen(StringValueCStr(path), RTLD_NOW | RTLD_LOCAL);
    if (!l->handle) {
        const char *err = dlerror();
        rb_raise(eLoadError, "%s", err ? err : "dlopen failed");
    }
    l->path = path;
    return obj;
}

static VALUE library_path(VALUE self) { return ((mg_library *)rb_check_typeddata(self, &library_type))->path; }

/* library.kernel(name): the function name in the library. Raises
 * Maurograd::CPU::LoadError if there is none. */
static VALUE library_kernel(VALUE self, VALUE vname)
{
    mg_library *l = rb_check_typeddata(self, &library_type);
    VALUE name = rb_str_new_frozen(rb_obj_as_string(vname));
    dlerror();
    void *sym = dlsym(l->handle, StringValueCStr(name));
    if (!sym) rb_raise(eLoadError, "no kernel %" PRIsVALUE " in %" PRIsVALUE, name, l->path);
    mg_kernel_ref *k;
    VALUE obj = TypedData_Make_Struct(cKernel, mg_kernel_ref, &kernel_type, k);
    k->fn = (mg_kernel_fn)sym;
    k->library = self;
    k->name = name;
    return obj;
}

static VALUE kernel_name(VALUE self) { return ((mg_kernel_ref *)rb_check_typeddata(self, &kernel_type))->name; }
static VALUE kernel_library(VALUE self) { return ((mg_kernel_ref *)rb_check_typeddata(self, &kernel_type))->library; }

/* kernel.call(inputs, outputs, sizes): runs the kernel on the inputs
 * (CPU arrays) and fresh arrays for the outputs ([dtype, shape] pairs),
 * which it returns; sizes: Integers, passed as int64_t. */
static VALUE kernel_call(VALUE self, VALUE inputs, VALUE outputs, VALUE vsizes)
{
    mg_kernel_ref *k = rb_check_typeddata(self, &kernel_type);
    Check_Type(inputs, T_ARRAY);
    Check_Type(outputs, T_ARRAY);
    Check_Type(vsizes, T_ARRAY);
    long nin = RARRAY_LEN(inputs), nout = RARRAY_LEN(outputs), nsizes = RARRAY_LEN(vsizes);
    if (nin + nout > MG_MAXBUF) rb_raise(rb_eArgError, "a kernel takes at most %d arrays, got %ld", MG_MAXBUF, nin + nout);
    if (nsizes > MG_MAXBUF) rb_raise(rb_eArgError, "a kernel takes at most %d sizes, got %ld", MG_MAXBUF, nsizes);

    char *buffers[MG_MAXBUF];
    int64_t sizes[MG_MAXBUF];
    for (long i = 0; i < nin; i++) buffers[i] = mg_data(mg_get(RARRAY_AREF(inputs, i)));
    for (long i = 0; i < nsizes; i++) sizes[i] = NUM2LL(RARRAY_AREF(vsizes, i));
    VALUE results = rb_ary_new_capa(nout);
    for (long i = 0; i < nout; i++) {
        VALUE spec = RARRAY_AREF(outputs, i);
        Check_Type(spec, T_ARRAY);
        if (RARRAY_LEN(spec) != 2) rb_raise(rb_eArgError, "an output is [dtype, shape]");
        ssize_t shape[MG_MAXDIM];
        int ndim = mg_parse_shape(RARRAY_AREF(spec, 1), shape);
        VALUE out = mg_new(mg_dtype_from_sym(RARRAY_AREF(spec, 0)), ndim, shape);
        rb_ary_push(results, out);
        buffers[nin + i] = mg_data(mg_get(out));
    }
    k->fn(buffers, sizes);
    RB_GC_GUARD(inputs);
    return results;
}

/* A kernel bound to the layouts of its buffers: each input's dtype, shape
 * and strides (along axes longer than 1: the others are never stepped
 * along), each output's dtype and shape; and the bytes of zeroed scratch
 * memory it takes after its outputs. */
typedef struct {
    mg_dtype dtype;
    int ndim;
    ssize_t shape[MG_MAXDIM];
    ssize_t strides[MG_MAXDIM];
} mg_layout;
typedef struct { mg_kernel_fn fn; VALUE kernel; long nin, nout; size_t scratch; mg_layout *layouts; } mg_bound;

static void bound_mark(void *p) { rb_gc_mark(((mg_bound *)p)->kernel); }
static void bound_free(void *p)
{
    mg_bound *b = p;
    xfree(b->layouts);
    xfree(b);
}
static size_t bound_size(const void *p)
{
    const mg_bound *b = p;
    return sizeof(mg_bound) + (size_t)(b->nin + b->nout) * sizeof(mg_layout);
}
static const rb_data_type_t bound_type = {
    "Maurograd::CPU::BoundKernel", { bound_mark, bound_free, bound_size }, 0, 0, 0
};

static void parse_layout(VALUE spec, mg_layout *l, int with_strides)
{
    Check_Type(spec, T_ARRAY);
    if (RARRAY_LEN(spec) != (with_strides ? 3 : 2))
        rb_raise(rb_eArgError, with_strides ? "an input is [dtype, shape, strides]" : "an output is [dtype, shape]");
    l->dtype = mg_dtype_from_sym(RARRAY_AREF(spec, 0));
    l->ndim = mg_parse_shape(RARRAY_AREF(spec, 1), l->shape);
    if (!with_strides) return;
    VALUE strides = RARRAY_AREF(spec, 2);
    Check_Type(strides, T_ARRAY);
    if (RARRAY_LEN(strides) != l->ndim) rb_raise(rb_eArgError, "strides don't fit the shape");
    for (int i = 0; i < l->ndim; i++) l->strides[i] = (ssize_t)NUM2LL(RARRAY_AREF(strides, i));
}

/* kernel.bind(inputs, outputs, scratch = 0): the kernel bound to its
 * inputs' layouts ([dtype, shape, strides] each, strides in elements) and
 * its outputs' ([dtype, shape] each), a CPU::BoundKernel; given scratch
 * bytes, each call passes that much zeroed memory after the outputs. */
static VALUE kernel_bind(int argc, VALUE *argv, VALUE self)
{
    VALUE inputs, outputs, vscratch;
    rb_scan_args(argc, argv, "21", &inputs, &outputs, &vscratch);
    mg_kernel_ref *k = rb_check_typeddata(self, &kernel_type);
    Check_Type(inputs, T_ARRAY);
    Check_Type(outputs, T_ARRAY);
    long long scratch = NIL_P(vscratch) ? 0 : NUM2LL(vscratch);
    if (scratch < 0) rb_raise(rb_eArgError, "scratch bytes must not be negative");
    long nin = RARRAY_LEN(inputs), nout = RARRAY_LEN(outputs);
    if (nin + nout + (scratch > 0) > MG_MAXBUF) rb_raise(rb_eArgError, "a kernel takes at most %d arrays, got %ld", MG_MAXBUF, nin + nout + (scratch > 0));
    mg_bound *b;
    VALUE obj = TypedData_Make_Struct(cBound, mg_bound, &bound_type, b);
    b->fn = k->fn;
    b->kernel = self;
    b->layouts = ZALLOC_N(mg_layout, nin + nout > 0 ? nin + nout : 1);
    for (long i = 0; i < nin; i++) parse_layout(RARRAY_AREF(inputs, i), &b->layouts[i], 1);
    for (long i = 0; i < nout; i++) parse_layout(RARRAY_AREF(outputs, i), &b->layouts[nin + i], 0);
    b->nin = nin;
    b->nout = nout;
    b->scratch = (size_t)scratch;
    return obj;
}

static VALUE bound_kernel(VALUE self) { return ((mg_bound *)rb_check_typeddata(self, &bound_type))->kernel; }

static int fits(VALUE v, const mg_layout *l)
{
    if (!mg_is_array(v)) return 0;
    const mg_array *a = mg_get(v);
    if (a->dtype != l->dtype || a->ndim != l->ndim) return 0;
    for (int i = 0; i < l->ndim; i++) {
        if (a->shape[i] != l->shape[i]) return 0;
        if (l->shape[i] != 1 && a->strides[i] != l->strides[i]) return 0;
    }
    return 1;
}

static int accepts(const mg_bound *b, VALUE inputs)
{
    Check_Type(inputs, T_ARRAY);
    if (RARRAY_LEN(inputs) != b->nin) return 0;
    for (long i = 0; i < b->nin; i++)
        if (!fits(RARRAY_AREF(inputs, i), &b->layouts[i])) return 0;
    return 1;
}

/* bound.accepts?(inputs): whether the inputs are CPU arrays laid out as
 * bound. */
static VALUE bound_accepts_p(VALUE self, VALUE inputs)
{
    return accepts(rb_check_typeddata(self, &bound_type), inputs) ? Qtrue : Qfalse;
}

/* bound.call(inputs): the outputs, fresh, computed from the inputs; nil,
 * computing nothing, unless the inputs are laid out as bound. */
static VALUE bound_call(VALUE self, VALUE inputs)
{
    mg_bound *b = rb_check_typeddata(self, &bound_type);
    if (!accepts(b, inputs)) return Qnil;
    char *buffers[MG_MAXBUF];
    int64_t none = 0;
    for (long i = 0; i < b->nin; i++) buffers[i] = mg_data(mg_get(RARRAY_AREF(inputs, i)));
    VALUE results = rb_ary_new_capa(b->nout);
    for (long i = 0; i < b->nout; i++) {
        const mg_layout *l = &b->layouts[b->nin + i];
        VALUE out = mg_new(l->dtype, l->ndim, l->shape);
        rb_ary_push(results, out);
        buffers[b->nin + i] = mg_data(mg_get(out));
    }
    if (b->scratch) {
        buffers[b->nin + b->nout] = ruby_xcalloc(1, b->scratch);
        b->fn(buffers, &none);
        ruby_xfree(buffers[b->nin + b->nout]);
    } else {
        b->fn(buffers, &none);
    }
    RB_GC_GUARD(inputs);
    return results;
}

void mg_init_kernel(void)
{
    eLoadError = rb_define_class_under(mg_mCPU, "LoadError", rb_eStandardError);
    cLibrary = rb_define_class_under(mg_mCPU, "Library", rb_cObject);
    rb_undef_alloc_func(cLibrary);
    rb_define_singleton_method(cLibrary, "open", library_s_open, 1);
    rb_define_method(cLibrary, "path", library_path, 0);
    rb_define_method(cLibrary, "kernel", library_kernel, 1);
    cKernel = rb_define_class_under(mg_mCPU, "Kernel", rb_cObject);
    rb_undef_alloc_func(cKernel);
    rb_define_method(cKernel, "name", kernel_name, 0);
    rb_define_method(cKernel, "library", kernel_library, 0);
    rb_define_method(cKernel, "call", kernel_call, 3);
    rb_define_method(cKernel, "bind", kernel_bind, -1);
    cBound = rb_define_class_under(mg_mCPU, "BoundKernel", rb_cObject);
    rb_undef_alloc_func(cBound);
    rb_define_method(cBound, "kernel", bound_kernel, 0);
    rb_define_method(cBound, "accepts?", bound_accepts_p, 1);
    rb_define_method(cBound, "call", bound_call, 1);
}
