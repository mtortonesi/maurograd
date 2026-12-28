/* Compiling generated kernels (NVRTC), loading and launching them.
 *
 * Kernels are compiled to machine code for the GPU at hand (a cubin), not
 * to PTX: a toolkit newer than the driver writes PTX the driver rejects
 * (CUDA_ERROR_UNSUPPORTED_PTX_VERSION), while it takes the machine code.
 *
 * A kernel takes one struct, whose fields are all 8 bytes wide, packed
 * here and declared in the generated source (lib/maurograd/cuda/): there
 * are the shapes and strides, so that a kernel runs on arrays of any
 * layout. */
#include "mg_cuda.h"
#include "ruby/thread.h"
#include <nvrtc.h>
#include <string.h>

#define MAXBUF 32
#define MAXPARAM 32
#define BLOCK 256 /* threads per block */
#define CHUNK 256 /* elements a thread reduces */

static VALUE eCompileError, cLibrary, cFunction;

/* ---------- compilation ---------- */

typedef struct { nvrtcProgram program; int n; const char **options; nvrtcResult result; } compilation;

static void *compile(void *p)
{
    compilation *c = p;
    c->result = nvrtcCompileProgram(c->program, c->n, c->options);
    return NULL;
}

/* CUDA.compile_source(source, options): the cubin, as a binary String.
 * Other Ruby threads run meanwhile, and can compile too. */
static VALUE cuda_compile_source(VALUE mod, VALUE source, VALUE options)
{
    StringValueCStr(source);
    Check_Type(options, T_ARRAY);
    int n = (int)RARRAY_LEN(options);
    VALUE tmp;
    const char **opts = ALLOCV_N(const char *, tmp, n + 1);
    for (int i = 0; i < n; i++) {
        VALUE o = rb_ary_entry(options, i);
        opts[i] = StringValueCStr(o);
    }
    nvrtcProgram prog;
    nvrtcResult r = nvrtcCreateProgram(&prog, RSTRING_PTR(source), "maurograd.cu", 0, NULL, NULL);
    if (r != NVRTC_SUCCESS) rb_raise(eCompileError, "NVRTC: %s", nvrtcGetErrorString(r));
    compilation c = { prog, n, opts, NVRTC_SUCCESS };
    rb_thread_call_without_gvl(compile, &c, NULL, NULL);
    r = c.result;
    if (r != NVRTC_SUCCESS) {
        size_t len = 0;
        nvrtcGetProgramLogSize(prog, &len);
        VALUE log = rb_str_new(NULL, (long)len);
        if (len) nvrtcGetProgramLog(prog, RSTRING_PTR(log));
        nvrtcDestroyProgram(&prog);
        rb_raise(eCompileError, "NVRTC: %s\n%s", nvrtcGetErrorString(r), len ? RSTRING_PTR(log) : "");
    }
    size_t size = 0;
    nvrtcGetCUBINSize(prog, &size);
    VALUE cubin = rb_str_new(NULL, (long)size);
    r = nvrtcGetCUBIN(prog, RSTRING_PTR(cubin));
    nvrtcDestroyProgram(&prog);
    if (r != NVRTC_SUCCESS) rb_raise(eCompileError, "NVRTC: %s", nvrtcGetErrorString(r));
    ALLOCV_END(tmp);
    RB_GC_GUARD(options);
    return cubin;
}

/* CUDA.compiler_version: NVRTC's, [major, minor]. */
static VALUE cuda_compiler_version(VALUE mod)
{
    int major = 0, minor = 0;
    nvrtcVersion(&major, &minor);
    return rb_assoc_new(INT2NUM(major), INT2NUM(minor));
}

/* CUDA.compiler_architectures: the compute capabilities NVRTC compiles
 * for, as Integers (120 for 12.0). */
static VALUE cuda_compiler_architectures(VALUE mod)
{
    int n = 0;
    nvrtcGetNumSupportedArchs(&n);
    int *archs = ALLOCA_N(int, n > 0 ? n : 1);
    nvrtcGetSupportedArchs(archs);
    VALUE ary = rb_ary_new_capa(n);
    for (int i = 0; i < n; i++) rb_ary_push(ary, INT2NUM(archs[i]));
    return ary;
}

/* ---------- libraries and functions ---------- */

/* A loaded cubin. Never unloaded: kernels already queued may need it, and
 * the backend keeps every library anyway. */
static const rb_data_type_t library_type = { "Maurograd::CUDA::Library", { NULL, NULL, NULL }, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY };

typedef struct {
    CUfunction function;
    int nin, nout, nparams;
    mgc_dtype in[MAXBUF], out[MAXBUF];
} mgc_function;

static size_t function_memsize(const void *p) { return sizeof(mgc_function); }

static const rb_data_type_t function_type = { "Maurograd::CUDA::Function", { NULL, RUBY_TYPED_DEFAULT_FREE, function_memsize }, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY };

static mgc_function *function_get(VALUE v)
{
    return rb_check_typeddata(v, &function_type);
}

CUfunction mgc_function_handle(VALUE v) { return function_get(v)->function; }

/* CUDA.load(cubin): the Library. */
static VALUE cuda_load(VALUE mod, VALUE cubin)
{
    StringValue(cubin);
    mgc_enter();
    CUmodule module;
    mgc_check(cuModuleLoadData(&module, RSTRING_PTR(cubin)), "loading a kernel");
    RB_GC_GUARD(cubin);
    return TypedData_Wrap_Struct(cLibrary, &library_type, module);
}

/* Library#function(name, input dtypes, output dtypes, number of params) */
static VALUE library_function(VALUE self, VALUE name, VALUE ins, VALUE outs, VALUE nparams)
{
    CUmodule module = rb_check_typeddata(self, &library_type);
    Check_Type(ins, T_ARRAY);
    Check_Type(outs, T_ARRAY);
    long ni = RARRAY_LEN(ins), no = RARRAY_LEN(outs), np = NUM2LONG(nparams);
    if (ni + no > MAXBUF || np < 0 || np > MAXPARAM)
        rb_raise(rb_eArgError, "a kernel takes at most %d arrays and %d numbers", MAXBUF, MAXPARAM);
    mgc_function *f;
    VALUE v = TypedData_Make_Struct(cFunction, mgc_function, &function_type, f);
    f->nin = (int)ni;
    f->nout = (int)no;
    f->nparams = (int)np;
    for (int i = 0; i < ni; i++) f->in[i] = mgc_dtype_from_sym(rb_ary_entry(ins, i));
    for (int i = 0; i < no; i++) f->out[i] = mgc_dtype_from_sym(rb_ary_entry(outs, i));
    mgc_enter();
    mgc_check(cuModuleGetFunction(&f->function, module, StringValueCStr(name)), "finding a kernel");
    return v;
}

/* ---------- launching ---------- */

void mgc_launch(CUfunction f, size_t threads, void *args, size_t nbytes)
{
    size_t blocks = (threads + BLOCK - 1) / BLOCK;
    if (blocks > INT32_MAX) rb_raise(rb_eArgError, "too many elements for one kernel: %lu", (unsigned long)threads);
    void *extra[] = { CU_LAUNCH_PARAM_BUFFER_POINTER, args, CU_LAUNCH_PARAM_BUFFER_SIZE, &nbytes, CU_LAUNCH_PARAM_END };
    mgc_check(cuLaunchKernel(f, (unsigned)blocks, 1, 1, threads < BLOCK ? (unsigned)threads : BLOCK, 1, 1, 0, mgc_stream(), NULL, extra), "launching a kernel");
}

typedef struct { uint64_t ptr; int64_t strides[MGC_MAXDIM]; } buffer_arg;

/* struct mg_args of the elementwise kernels, params following the last
 * buffer used. */
typedef struct {
    int64_t n, ndim, shape[MGC_MAXDIM];
    uint64_t rest[MAXBUF * (sizeof(buffer_arg) / 8) + MAXPARAM];
} map_args;

/* Launches f over an iteration shape: outputs (of that shape), then
 * inputs (broadcast to it), then params. Axes of size 1 are dropped, and
 * axes every array steps through as one are merged, as the CPU backend's
 * iterator does (ext/maurograd_cpu/iter.c). */
static void run_map(const mgc_function *f, int ndim, const ssize_t *shape, mgc_array **outs, mgc_array **ins, VALUE params)
{
    int nb = f->nout + f->nin;
    map_args args;
    buffer_arg *b = (buffer_arg *)args.rest;
    size_t n = 1;
    for (int i = 0; i < ndim; i++) n *= (size_t)shape[i];
    if (n == 0) return;

    int64_t st[MAXBUF][MGC_MAXDIM];
    for (int k = 0; k < nb; k++) {
        const mgc_array *a = k < f->nout ? outs[k] : ins[k - f->nout];
        for (int i = 0; i < ndim; i++) {
            int j = i - (ndim - a->ndim);
            st[k][i] = (j < 0 || a->shape[j] == 1) ? 0 : a->strides[j];
        }
        b[k].ptr = mgc_data(a);
    }
    int nd = 0;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] == 1) continue;
        int merge = nd > 0;
        for (int k = 0; k < nb && merge; k++) merge = b[k].strides[nd - 1] == st[k][i] * shape[i];
        if (merge) args.shape[nd - 1] *= shape[i];
        else args.shape[nd++] = shape[i];
        for (int k = 0; k < nb; k++) b[k].strides[nd - 1] = st[k][i];
    }
    args.n = (int64_t)n;
    args.ndim = nd;
    double *p = (double *)(b + nb);
    for (int i = 0; i < f->nparams; i++) p[i] = NUM2DBL(rb_ary_entry(params, i));
    mgc_launch(f->function, n, &args, (size_t)((char *)(p + f->nparams) - (char *)&args));
}

static VALUE shape_inspect(const mgc_array *a)
{
    VALUE s = rb_ary_new();
    for (int i = 0; i < a->ndim; i++) rb_ary_push(s, LONG2NUM(a->shape[i]));
    return rb_inspect(s);
}

/* The inputs, checked against f's, and the shape they broadcast to. */
static int map_inputs(const mgc_function *f, VALUE inputs, VALUE params, mgc_array **in, ssize_t *shape)
{
    Check_Type(inputs, T_ARRAY);
    Check_Type(params, T_ARRAY);
    if (RARRAY_LEN(inputs) != f->nin) rb_raise(rb_eArgError, "the kernel takes %d arrays, got %ld", f->nin, RARRAY_LEN(inputs));
    if (RARRAY_LEN(params) != f->nparams) rb_raise(rb_eArgError, "the kernel takes %d numbers, got %ld", f->nparams, RARRAY_LEN(params));
    int ndim = 0;
    for (int k = 0; k < f->nin; k++) {
        in[k] = mgc_get(rb_ary_entry(inputs, k));
        if (in[k]->dtype != f->in[k])
            rb_raise(rb_eArgError, "operand %d is %" PRIsVALUE ", expected %" PRIsVALUE, k, rb_sym2str(mgc_dtype_sym(in[k]->dtype)), rb_sym2str(mgc_dtype_sym(f->in[k])));
        if (in[k]->ndim > ndim) ndim = in[k]->ndim;
    }
    for (int i = 0; i < ndim; i++) {
        shape[i] = 1;
        for (int k = 0; k < f->nin; k++) {
            int j = i - (ndim - in[k]->ndim);
            ssize_t d = j < 0 ? 1 : in[k]->shape[j];
            if (d == 1 || d == shape[i]) continue;
            if (shape[i] != 1) rb_raise(rb_eArgError, "shapes %" PRIsVALUE " and %" PRIsVALUE " don't broadcast", shape_inspect(in[0]), shape_inspect(in[k]));
            shape[i] = d;
        }
    }
    return ndim;
}

/* Function#map(inputs, params): the outputs, fresh arrays of the shape
 * the inputs broadcast to. */
static VALUE function_map(VALUE self, VALUE inputs, VALUE params)
{
    mgc_function *f = function_get(self);
    mgc_array *in[MAXBUF], *out[MAXBUF];
    ssize_t shape[MGC_MAXDIM];
    mgc_enter();
    int ndim = map_inputs(f, inputs, params, in, shape);
    VALUE outputs = rb_ary_new_capa(f->nout);
    for (int k = 0; k < f->nout; k++) {
        VALUE v = mgc_new(f->out[k], ndim, shape);
        rb_ary_push(outputs, v);
        out[k] = mgc_get(v);
    }
    run_map(f, ndim, shape, out, in, params);
    RB_GC_GUARD(inputs);
    return outputs;
}

/* Function#map_into(output, inputs, params): writes a one-output kernel's
 * results into an array, which may be a view. Arrays are immutable once
 * Ruby code has them: only for building a new one in parts. */
static VALUE function_map_into(VALUE self, VALUE output, VALUE inputs, VALUE params)
{
    mgc_function *f = function_get(self);
    mgc_array *in[MAXBUF], *out = mgc_get(output);
    ssize_t shape[MGC_MAXDIM];
    mgc_enter();
    int ndim = map_inputs(f, inputs, params, in, shape);
    int same = f->nout == 1 && out->dtype == f->out[0] && out->ndim == ndim;
    for (int i = 0; i < ndim && same; i++) same = out->shape[i] == shape[i];
    if (!same) rb_raise(rb_eArgError, "map_into: the output doesn't fit the kernel's result");
    run_map(f, ndim, shape, &out, in, params);
    RB_GC_GUARD(inputs);
    return output;
}

/* Function#run(inputs, shapes, integers, blocks = nil): the outputs, fresh
 * arrays of the shapes, of a kernel with a loop of its own (as
 * Emitter::POOLING): a thread per element of the first output or, given
 * their number, blocks of CUDA::BLOCK threads. It takes a pointer per
 * output, then per input, all contiguous, then the integers. */
static VALUE function_run(int argc, VALUE *argv, VALUE self)
{
    VALUE inputs, shapes, integers, blocks;
    rb_scan_args(argc, argv, "31", &inputs, &shapes, &integers, &blocks);
    mgc_function *f = function_get(self);
    Check_Type(inputs, T_ARRAY);
    Check_Type(shapes, T_ARRAY);
    Check_Type(integers, T_ARRAY);
    if (RARRAY_LEN(inputs) != f->nin || RARRAY_LEN(shapes) != f->nout || RARRAY_LEN(integers) != f->nparams || f->nout == 0)
        rb_raise(rb_eArgError, "the kernel takes %d arrays and %d numbers, and gives %d arrays", f->nin, f->nparams, f->nout);
    uint64_t args[MAXBUF + MAXPARAM];
    int n = f->nout;
    for (int i = 0; i < f->nin; i++) {
        mgc_array *x = mgc_get(rb_ary_entry(inputs, i));
        if (x->dtype != f->in[i]) rb_raise(rb_eArgError, "operand %d has the wrong dtype", i);
        if (!mgc_contiguous(x)) rb_raise(rb_eArgError, "operand %d must be contiguous", i);
        args[n++] = mgc_data(x);
    }
    for (int i = 0; i < f->nparams; i++) args[n++] = (uint64_t)NUM2LL(rb_ary_entry(integers, i));
    mgc_enter();
    VALUE outputs = rb_ary_new_capa(f->nout);
    size_t threads = 0;
    for (int k = 0; k < f->nout; k++) {
        ssize_t shape[MGC_MAXDIM];
        int ndim = mgc_parse_shape(rb_ary_entry(shapes, k), shape);
        VALUE v = mgc_new(f->out[k], ndim, shape);
        rb_ary_push(outputs, v);
        mgc_array *y = mgc_get(v);
        args[k] = mgc_data(y);
        if (k == 0) threads = y->size;
    }
    if (!NIL_P(blocks)) threads = NUM2SIZET(blocks) * BLOCK;
    if (threads) mgc_launch(f->function, threads, args, (size_t)n * sizeof(args[0]));
    RB_GC_GUARD(inputs);
    return outputs;
}

/* ---------- reductions ---------- */

/* struct mg_reduce_args of the reduction kernels: output k (of the kept
 * axes) is accumulated from its `count` elements (along the reduced axes)
 * by `chunks` threads, CHUNK elements each. */
typedef struct { int64_t ndim, shape[MGC_MAXDIM], strides[MGC_MAXDIM]; } axes_arg;
typedef struct {
    uint64_t in, out;
    int64_t kept, count, chunk, chunks;
    axes_arg keep, reduce;
} reduce_args;

static void add_axis(axes_arg *a, ssize_t d, ssize_t stride)
{
    if (d == 1) return;
    if (a->ndim > 0 && a->strides[a->ndim - 1] == stride * d) {
        a->shape[a->ndim - 1] *= d;
        a->strides[a->ndim - 1] = stride;
        return;
    }
    a->shape[a->ndim] = d;
    a->strides[a->ndim++] = stride;
}

/* CUDA.reduce(functions, accumulator dtype, empty value, x, axes,
 * keepdims).
 *
 * In passes: each turns every CHUNK elements of a sum (or maximum) into
 * one partial result, until one is left. functions: [x to partials, x to
 * the result, partials to partials, partials to the result]. The
 * accumulator dtype only gives the partials' size: sums of i32 keep int64
 * in f64's 8 bytes. */
static VALUE cuda_reduce(VALUE mod, VALUE functions, VALUE vacc, VALUE empty, VALUE vx, VALUE vaxes, VALUE keepdims)
{
    mgc_array *x = mgc_get(vx);
    mgc_dtype acc = mgc_dtype_from_sym(vacc);
    Check_Type(functions, T_ARRAY);
    if (RARRAY_LEN(functions) != 4) rb_raise(rb_eArgError, "reduce takes 4 kernels");
    CUfunction fns[4];
    for (int i = 0; i < 4; i++) fns[i] = function_get(rb_ary_entry(functions, i))->function;

    int mask[MGC_MAXDIM] = {0};
    Check_Type(vaxes, T_ARRAY);
    if (RARRAY_LEN(vaxes) == 0) return vx;
    for (long i = 0; i < RARRAY_LEN(vaxes); i++) {
        long axis = NUM2LONG(rb_ary_entry(vaxes, i));
        if (axis < 0) axis += x->ndim;
        if (axis < 0 || axis >= x->ndim) rb_raise(rb_eArgError, "axis %ld is out of range for rank %d", NUM2LONG(rb_ary_entry(vaxes, i)), x->ndim);
        if (mask[axis]) rb_raise(rb_eArgError, "axis %ld is repeated", axis);
        mask[axis] = 1;
    }

    reduce_args args = {0};
    ssize_t shape[MGC_MAXDIM];
    int ndim = 0;
    args.kept = args.count = 1;
    for (int i = 0; i < x->ndim; i++) {
        if (mask[i]) {
            args.count *= x->shape[i];
            add_axis(&args.reduce, x->shape[i], x->strides[i]);
            if (RTEST(keepdims)) shape[ndim++] = 1;
        } else {
            args.kept *= x->shape[i];
            add_axis(&args.keep, x->shape[i], x->strides[i]);
            shape[ndim++] = x->shape[i];
        }
    }
    mgc_enter();
    VALUE vy = mgc_new(x->dtype, ndim, shape);
    if (args.kept == 0) return vy;
    if (args.count == 0) {
        VALUE filled = rb_funcall(mgc_mCUDA, rb_intern("full"), 3, rb_funcall(vy, rb_intern("shape"), 0), empty, mgc_dtype_sym(x->dtype));
        return filled;
    }

    VALUE from = vx;
    args.in = mgc_data(x);
    args.chunk = CHUNK;
    for (int first = 1;; first = 0) {
        args.chunks = (args.count + CHUNK - 1) / CHUNK;
        int last = args.chunks == 1;
        ssize_t partials = args.kept * args.chunks;
        VALUE to = last ? vy : mgc_new(acc, 1, &partials);
        args.out = mgc_data(mgc_get(to));
        mgc_launch(fns[(first ? 0 : 2) + last], (size_t)partials, &args, sizeof(args));
        if (!first) mgc_release(from);
        if (last) return vy;

        /* The next pass reads the partials: [kept, chunks], contiguous. */
        from = to;
        args.in = args.out;
        args.count = args.chunks;
        memset(&args.keep, 0, sizeof(args.keep));
        memset(&args.reduce, 0, sizeof(args.reduce));
        add_axis(&args.keep, args.kept, args.chunks);
        add_axis(&args.reduce, args.chunks, 1);
    }
}

void mgc_init_kernel(void)
{
    eCompileError = rb_define_class_under(mgc_mCUDA, "CompileError", mgc_eError);
    cLibrary = rb_define_class_under(mgc_mCUDA, "Library", rb_cObject);
    cFunction = rb_define_class_under(mgc_mCUDA, "Function", rb_cObject);
    rb_undef_alloc_func(cLibrary);
    rb_undef_alloc_func(cFunction);
    rb_define_module_function(mgc_mCUDA, "compile_source", cuda_compile_source, 2);
    rb_define_module_function(mgc_mCUDA, "compiler_version", cuda_compiler_version, 0);
    rb_define_module_function(mgc_mCUDA, "compiler_architectures", cuda_compiler_architectures, 0);
    rb_define_module_function(mgc_mCUDA, "load", cuda_load, 1);
    rb_define_module_function(mgc_mCUDA, "reduce", cuda_reduce, 6);
    rb_define_method(cLibrary, "function", library_function, 4);
    rb_define_method(cFunction, "map", function_map, 2);
    rb_define_method(cFunction, "map_into", function_map_into, 3);
    rb_define_method(cFunction, "run", function_run, -1);
    rb_define_const(mgc_mCUDA, "BLOCK", INT2FIX(BLOCK));
}
