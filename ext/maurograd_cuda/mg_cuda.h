/* maurograd_cuda: the CUDA backend's arrays, memory and kernel launches.
 *
 * Maurograd::CUDA::Array is, like Maurograd::CPU::Array, an N-d view
 * (dtype, shape, strides, offset) of a reference-counted storage block,
 * here in GPU memory. The kernels are not in this extension: they are
 * generated as CUDA C++ (lib/maurograd/cuda/), compiled at runtime by
 * NVRTC and launched from here. Matrix products are cuBLAS's, LU
 * factorizations cuSOLVER's, and convolutions cuDNN's.
 *
 * All the work goes to one stream, in order, and nothing waits for it but
 * copies to and from the host. That order is also what makes the memory
 * pool safe: a block freed by Ruby can be handed out again at once, though
 * the GPU may not have run the kernels using it yet, as whatever uses it
 * next is queued behind them. */
#ifndef MG_CUDA_H
#define MG_CUDA_H

#include "ruby.h"
#include <cuda.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define MGC_MAXDIM 8

typedef enum { MGC_F32 = 0, MGC_F64 = 1, MGC_I32 = 2 } mgc_dtype;

typedef struct mgc_storage {
    size_t refcount;
    size_t capacity;          /* bytes: the pool's size class */
    int size_class;
    CUdeviceptr ptr;          /* 0 for an empty block */
    struct mgc_storage *next; /* in the pool's free list */
} mgc_storage;

typedef struct {
    mgc_storage *storage;
    mgc_dtype dtype;
    int ndim;
    ssize_t shape[MGC_MAXDIM];
    ssize_t strides[MGC_MAXDIM]; /* in elements; 0 along broadcast axes */
    ssize_t offset;              /* in elements */
    size_t size;                 /* number of elements */
} mgc_array;

/* Elements a thread adds up, one after the other, in a pass of a reduction
 * (CUDA.reduce, and the kernels lib/maurograd/cuda/fusion.rb writes, which
 * must add in the same order). More would keep a small sum waiting for a
 * few slow threads: with 256, summing [128, 6, 28, 28] over all axes but
 * the second took twice as long on an RTX 5090. */
#define MGC_CHUNK 32

extern VALUE mgc_mCUDA, mgc_cArray, mgc_eError;

/* --- maurograd_cuda.c --- */
/* Makes the GPU's context current on this thread, creating it on first
 * use. Every function that calls the driver starts with it. */
void mgc_enter(void);
CUstream mgc_stream(void);
void mgc_check(CUresult result, const char *what); /* raises CUDA::Error */
void mgc_sync(void);                               /* waits, without the GVL */

/* --- memory.c --- */
mgc_storage *mgc_storage_new(size_t nbytes);
void mgc_storage_release(mgc_storage *s);
void mgc_init_memory(void);

/* --- array.c --- */
size_t mgc_itemsize(mgc_dtype dtype);
mgc_dtype mgc_dtype_from_sym(VALUE sym);
VALUE mgc_dtype_sym(mgc_dtype dtype);
mgc_array *mgc_get(VALUE v); /* raises TypeError unless a CUDA::Array, Error for one released */
void mgc_release(VALUE v);   /* CUDA.release, of one; ignores other objects */
VALUE mgc_new(mgc_dtype dtype, int ndim, const ssize_t *shape);
CUdeviceptr mgc_data(const mgc_array *a); /* address of the first element */
/* Reads a shape from a Ruby Array; the number of dimensions. */
int mgc_parse_shape(VALUE ary, ssize_t *shape);
int mgc_contiguous(const mgc_array *a);
/* Sets every element of a contiguous array to the itemsize bytes given. */
void mgc_fill(const mgc_array *a, const void *bytes);
void mgc_init_array(void);

/* --- kernel.c --- */
/* Queues a kernel: its threads, and the struct it takes, packed. */
void mgc_launch(CUfunction f, size_t threads, void *args, size_t nbytes);
CUfunction mgc_function_handle(VALUE v); /* of a CUDA::Function */
void mgc_init_kernel(void);

/* --- fusion.c --- */
void mgc_init_fusion(void);

/* --- linalg.c --- */
void mgc_init_linalg(void);

/* --- conv.c --- */
void mgc_init_conv(void);

#endif
