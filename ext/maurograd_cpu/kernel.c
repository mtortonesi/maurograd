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
 * the layouts: the code that generated it checks them. */
#include "mg_cpu.h"
#include <dlfcn.h>

#define MG_MAXBUF 256

static VALUE cLibrary, cKernel, eLoadError;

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
}
