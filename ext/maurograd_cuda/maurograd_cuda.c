/* The GPU's context and stream, errors, and the extension's entry point. */
#include "mg_cuda.h"
#include "ruby/thread.h"
#include <unistd.h>

VALUE mgc_mCUDA, mgc_cArray, mgc_eError;

static CUcontext context;
static CUstream stream;
static CUdevice device;
static pid_t owner; /* the process that made the context */

void mgc_check(CUresult result, const char *what)
{
    if (result == CUDA_SUCCESS) return;
    const char *name = NULL, *text = NULL;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &text);
    rb_raise(mgc_eError, "%s: %s (%s)", what, text ? text : "unknown error", name ? name : "?");
}

void mgc_enter(void)
{
    if (!context) {
        mgc_check(cuInit(0), "initializing CUDA");
        mgc_check(cuDeviceGet(&device, 0), "finding a GPU");
        CUcontext c;
        mgc_check(cuDevicePrimaryCtxRetain(&c, device), "creating the GPU's context");
        mgc_check(cuCtxSetCurrent(c), "entering the GPU's context");
        mgc_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "creating a stream");
        context = c;
        owner = getpid();
        return;
    }
    if (getpid() != owner)
        rb_raise(mgc_eError, "CUDA can't be used in a forked process once its parent has used it: fork before the first use, or start a new process");
    /* Ruby threads run on several native ones, each with its own current
     * context. */
    CUcontext current = NULL;
    cuCtxGetCurrent(&current);
    if (current != context) mgc_check(cuCtxSetCurrent(context), "entering the GPU's context");
}

CUstream mgc_stream(void) { return stream; }

static void *synchronize(void *result)
{
    *(CUresult *)result = cuStreamSynchronize(stream);
    return NULL;
}

void mgc_sync(void)
{
    CUresult result = CUDA_SUCCESS;
    rb_thread_call_without_gvl(synchronize, &result, NULL, NULL);
    mgc_check(result, "running on the GPU");
}

/* CUDA.device_count: the GPUs the driver sees, 0 without a working
 * driver. */
static VALUE cuda_device_count(VALUE mod)
{
    int count = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS) return INT2FIX(0);
    return INT2NUM(count);
}

/* CUDA.device_info: the GPU's name, compute capability and memory, and
 * the CUDA version its driver supports. */
static VALUE cuda_device_info(VALUE mod)
{
    mgc_enter();
    char name[256] = "";
    int major = 0, minor = 0, driver = 0;
    size_t total = 0;
    mgc_check(cuDeviceGetName(name, sizeof(name), device), "reading the GPU's name");
    mgc_check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "reading the GPU's compute capability");
    mgc_check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "reading the GPU's compute capability");
    mgc_check(cuDeviceTotalMem(&total, device), "reading the GPU's memory");
    mgc_check(cuDriverGetVersion(&driver), "reading the driver's version");
    VALUE info = rb_hash_new();
    rb_hash_aset(info, ID2SYM(rb_intern("name")), rb_str_new_cstr(name));
    rb_hash_aset(info, ID2SYM(rb_intern("compute_capability")), rb_assoc_new(INT2NUM(major), INT2NUM(minor)));
    rb_hash_aset(info, ID2SYM(rb_intern("memory")), SIZET2NUM(total));
    rb_hash_aset(info, ID2SYM(rb_intern("driver")), rb_assoc_new(INT2NUM(driver / 1000), INT2NUM(driver % 1000 / 10)));
    return info;
}

/* CUDA.synchronize: waits until the GPU has done all it was given. */
static VALUE cuda_synchronize(VALUE mod)
{
    mgc_enter();
    mgc_sync();
    return Qnil;
}

void Init_maurograd_cuda(void)
{
    VALUE mMaurograd = rb_define_module("Maurograd");
    mgc_mCUDA = rb_define_module_under(mMaurograd, "CUDA");
    mgc_cArray = rb_define_class_under(mgc_mCUDA, "Array", rb_cObject);
    mgc_eError = rb_define_class_under(mgc_mCUDA, "Error", rb_eStandardError);
    rb_define_module_function(mgc_mCUDA, "device_count", cuda_device_count, 0);
    rb_define_module_function(mgc_mCUDA, "device_info", cuda_device_info, 0);
    rb_define_module_function(mgc_mCUDA, "synchronize", cuda_synchronize, 0);
    mgc_init_memory();
    mgc_init_array();
    mgc_init_kernel();
    mgc_init_fusion();
    mgc_init_linalg();
    mgc_init_conv();
}
