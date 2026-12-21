/* maurograd_cpu: the CPU backend's arrays and kernels, without Numo.
 *
 * Maurograd::CPU::Array is an N-d view (dtype, shape, strides, offset) of
 * a reference-counted storage block, shared by the views made from it
 * (transpose, slice, broadcast_to, reshape of contiguous data). Kernels
 * read any strides through one iterator (iter.c) and write fresh,
 * contiguous results: arrays are never modified in place from Ruby. */
#ifndef MG_CPU_H
#define MG_CPU_H

#include "ruby.h"
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>

#define MG_MAXDIM 8

/* BLAS and LAPACK calls run with the profilers' timer signals (SIGPROF
 * and SIGALRM: StackProf's cpu and wall modes) blocked on the calling
 * thread, and handled when the call returns. StackProf's handler walks the
 * Ruby stack of the thread it interrupts; interrupting a matrix product on
 * Accelerate, it died of SIGILL, and Ruby's crash report then hung,
 * spinning in BLAS (StackProf 0.2.28, Ruby 4.0, on an M5). Only matrix
 * products were seen to hang (not convolutions, whose matrix products run
 * without the GVL, nor LU solves and inverses of up to 1024 x 1024); those
 * are masked as well, for the cost of two system calls (0.25 us). */
typedef sigset_t mg_signals;

static inline void mg_block_timer_signals(mg_signals *old)
{
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGALRM);
    sigaddset(&set, SIGPROF);
    pthread_sigmask(SIG_BLOCK, &set, old);
}

static inline void mg_restore_signals(const mg_signals *old) { pthread_sigmask(SIG_SETMASK, old, NULL); }

typedef enum { MG_F32 = 0, MG_F64 = 1, MG_I32 = 2 } mg_dtype;

typedef struct {
    size_t refcount;
    size_t nbytes;
    void *data;
} mg_storage;

typedef struct {
    mg_storage *storage;
    mg_dtype dtype;
    int ndim;
    ssize_t shape[MG_MAXDIM];
    ssize_t strides[MG_MAXDIM]; /* in elements; 0 along broadcast axes */
    ssize_t offset;             /* in elements */
    size_t size;                /* number of elements */
} mg_array;

extern VALUE mg_mCPU, mg_cArray;
extern const rb_data_type_t mg_array_type;

/* --- array.c --- */
size_t mg_itemsize(mg_dtype dtype);
mg_dtype mg_dtype_from_sym(VALUE sym);
VALUE mg_dtype_sym(mg_dtype dtype);
int mg_is_float(mg_dtype dtype);
mg_array *mg_get(VALUE v);          /* raises TypeError unless a CPU::Array */
int mg_is_array(VALUE v);
/* A new contiguous array (uninitialized, or zeroed). */
VALUE mg_new(mg_dtype dtype, int ndim, const ssize_t *shape);
VALUE mg_new_zeroed(mg_dtype dtype, int ndim, const ssize_t *shape);
/* A view of src's storage with the given layout. */
VALUE mg_view(VALUE src, int ndim, const ssize_t *shape, const ssize_t *strides, ssize_t offset);
void *mg_data(const mg_array *a);  /* address of the first element */
int mg_contiguous(const mg_array *a);
/* A 0-d array of dtype holding a Ruby Numeric. */
VALUE mg_scalar(VALUE num, mg_dtype dtype);
/* Array, or Numeric converted to like's dtype. */
VALUE mg_operand(VALUE v, mg_dtype like);
/* Shape argument: a Ruby Array of non-negative Integers. */
int mg_parse_shape(VALUE ary, ssize_t *shape);
void mg_contiguous_strides(int ndim, const ssize_t *shape, ssize_t *strides);
void mg_init_array(void);

/* --- iter.c --- */
/* One inner loop over n elements: in[k] advance by istride[k] bytes, out
 * by ostride bytes. aux: the kernel's extra argument. */
typedef void (*mg_loop)(size_t n, char **in, const ssize_t *istride, char *out, ssize_t ostride, const void *aux);
/* Runs fn over out's elements, the inputs broadcast to out's shape (each
 * input has at most out's rank; missing leading axes broadcast). */
void mg_iterate(int nin, mg_array **ins, mg_array *out, mg_loop fn, const void *aux);
/* The broadcast shape of two shapes; raises ArgumentError if they don't
 * broadcast. Returns the rank. */
int mg_broadcast_shape(const mg_array *a, const mg_array *b, ssize_t *shape);
/* Copies src (same dtype, broadcastable) into the view dst. */
void mg_copy_into(mg_array *dst, mg_array *src);
VALUE mg_contiguous_copy(VALUE v);
void mg_init_iter(void);

/* --- elementwise.c, reduce.c, shape.c, linalg.c --- */
void mg_init_elementwise(void);
void mg_init_reduce(void);
void mg_init_shape(void);
void mg_init_linalg(void);
void mg_init_nn(void);
void mg_init_random(void);
void mg_init_kernel(void);

#endif
