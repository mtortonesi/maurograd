/* GPU memory: a pool of blocks, kept when arrays are freed and handed out
 * again. cuMemAlloc and cuMemFree are slow, and cuMemFree waits for the
 * GPU to finish.
 *
 * Arrays are freed by Ruby's garbage collector, which knows nothing of GPU
 * memory: to it, an array of a gigabyte is a small object. So the pool runs
 * it: when it has no free block of the size asked for, and the live memory
 * has grown, since the last collection, by as much as was live after it
 * (and at least a sixteenth of the GPU's memory, or GC_MIN if that is
 * more), it collects and looks again before it takes more memory from
 * the driver. The sixteenth spreads the collections over many steps of a
 * small model.
 *
 * These are minor collections, which look at young objects only: they take
 * a fraction of a millisecond, where a full one takes milliseconds, as long
 * as a training step, and nearly all the garbage of a step is young. If one
 * leaves more than half of that growth, a full one follows, which finds the
 * old garbage too.
 *
 * Garbage thus never exceeds the live arrays, or that, by much, and a
 * loop that allocates the same sizes settles on a fixed set of blocks. If
 * the driver has no more memory, the pool collects, gives its free blocks
 * back and tries once more.
 *
 * Only the thread holding the GVL gets here, so there are no locks. */
#include "mg_cuda.h"
#include "ruby/thread.h"
#include <string.h>
#include <time.h>

#define GC_MIN ((size_t)256 << 20)
#define MIN_LOG2 8 /* the smallest block: 256 bytes */
#define CLASSES (64 * 8)

static mgc_storage *free_blocks[CLASSES];
static size_t live, cached; /* bytes in arrays, in free blocks */
static size_t live_after_gc; /* what the last full collection left, or less */
static size_t collections;

/* Blocks come in 8 sizes per power of two (less than 12.5% is wasted). */
static int size_class(size_t nbytes, size_t *capacity)
{
    if (nbytes <= ((size_t)1 << MIN_LOG2)) {
        *capacity = (size_t)1 << MIN_LOG2;
        return MIN_LOG2 * 8;
    }
    int log2 = 63 - __builtin_clzll((unsigned long long)nbytes);
    size_t step = (size_t)1 << (log2 - 3);
    size_t steps = (nbytes - ((size_t)1 << log2) + step - 1) / step; /* 0..8 */
    *capacity = ((size_t)1 << log2) + steps * step;
    return log2 * 8 + (int)steps; /* 8 steps: the next power of two */
}

static mgc_storage *take(int cls)
{
    mgc_storage *s = free_blocks[cls];
    if (s) {
        free_blocks[cls] = s->next;
        cached -= s->capacity;
    }
    return s;
}

/* How much the live memory grows before a collection. */
static size_t allowance(void)
{
    static size_t least;
    if (!least) {
        CUdevice device;
        size_t total = 0;
        if (cuCtxGetDevice(&device) != CUDA_SUCCESS || cuDeviceTotalMem(&total, device) != CUDA_SUCCESS) total = 0;
        least = total / 16 > GC_MIN ? total / 16 : GC_MIN;
    }
    return live_after_gc > least ? live_after_gc : least;
}

#ifdef TRUFFLERUBY
static void *pause_1ms(void *arg)
{
    nanosleep(&(struct timespec){ 0, 1000000 }, NULL);
    return NULL;
}
#endif

/* A full garbage collection. */
static void collect(void)
{
    rb_gc();
#ifdef TRUFFLERUBY
    /* There rb_gc returns before the garbage is freed: another thread does
     * that, once this one releases the lock on extensions (as only
     * rb_thread_call_without_gvl does). Waits until it has freed some and
     * then no more for 5 ms, or, if it frees nothing, for half a second:
     * on a busy machine it can take long to start. */
    const size_t start = live;
    size_t last = live;
    for (int waited = 0, idle = 0; waited < 500 && !(live < start && idle >= 5); waited++) {
        rb_thread_call_without_gvl(pause_1ms, NULL, NULL, NULL);
        idle = live == last ? idle + 1 : 0;
        last = live;
    }
#endif
    live_after_gc = live;
    collections++;
}

/* A minor collection, and a full one if it doesn't free enough. */
static void collect_garbage(void)
{
#ifndef TRUFFLERUBY /* its GC.start has no minor collections */
    const size_t enough = live_after_gc + allowance() / 2;
    VALUE options = rb_hash_new();
    rb_hash_aset(options, ID2SYM(rb_intern("full_mark")), Qfalse);
    rb_funcallv_kw(rb_mGC, rb_intern("start"), 1, &options, RB_PASS_KEYWORDS);
    if (live <= enough) {
        if (live < live_after_gc) live_after_gc = live;
        collections++;
        return;
    }
#endif
    collect();
}

/* Gives the free blocks back to the driver. */
static void release_cached(void)
{
    if (!cached) return;
    mgc_sync();
    for (int i = 0; i < CLASSES; i++) {
        mgc_storage *s;
        while ((s = take(i))) {
            CUresult result = cuMemFree(s->ptr);
            ruby_xfree(s);
            mgc_check(result, "freeing GPU memory");
        }
    }
}

mgc_storage *mgc_storage_new(size_t nbytes)
{
    mgc_storage *s;
    if (nbytes == 0) {
        s = ruby_xcalloc(1, sizeof(mgc_storage));
        s->refcount = 1;
        return s;
    }
    if (nbytes > ((size_t)1 << 48)) rb_raise(rb_eNoMemError, "failed to allocate %lu bytes on the GPU", (unsigned long)nbytes);

    mgc_enter();
    size_t capacity;
    int cls = size_class(nbytes, &capacity);
    s = take(cls);
    if (!s && live >= live_after_gc + allowance()) {
        collect_garbage();
        s = take(cls);
    }
    if (!s) {
        CUdeviceptr ptr = 0;
        CUresult result = cuMemAlloc(&ptr, capacity);
        if (result == CUDA_ERROR_OUT_OF_MEMORY) {
            collect();
            s = take(cls);
            if (!s) {
                release_cached();
                result = cuMemAlloc(&ptr, capacity);
            }
        }
        if (!s) {
            if (result == CUDA_ERROR_OUT_OF_MEMORY)
                rb_raise(rb_eNoMemError, "failed to allocate %lu bytes on the GPU (%lu in use by arrays)", (unsigned long)nbytes, (unsigned long)live);
            mgc_check(result, "allocating GPU memory");
            s = ruby_xcalloc(1, sizeof(mgc_storage));
            s->ptr = ptr;
            s->capacity = capacity;
            s->size_class = cls;
        }
    }
    s->refcount = 1;
    s->next = NULL;
    live += s->capacity;
    return s;
}

/* Called by the garbage collector too: no Ruby calls, and none to the
 * driver. */
void mgc_storage_release(mgc_storage *s)
{
    if (!s || --s->refcount > 0) return;
    if (!s->ptr) {
        ruby_xfree(s);
        return;
    }
    live -= s->capacity;
    cached += s->capacity;
    s->next = free_blocks[s->size_class];
    free_blocks[s->size_class] = s;
}

/* CUDA.memory: bytes in arrays and in free blocks, and the garbage
 * collections the pool has run. */
static VALUE cuda_memory(VALUE mod)
{
    VALUE h = rb_hash_new();
    rb_hash_aset(h, ID2SYM(rb_intern("live")), SIZET2NUM(live));
    rb_hash_aset(h, ID2SYM(rb_intern("cached")), SIZET2NUM(cached));
    rb_hash_aset(h, ID2SYM(rb_intern("collections")), SIZET2NUM(collections));
    return h;
}

/* CUDA.release_memory: gives the pool's free blocks back to the driver. */
static VALUE cuda_release_memory(VALUE mod)
{
    mgc_enter();
    release_cached();
    return Qnil;
}

void mgc_init_memory(void)
{
    rb_define_module_function(mgc_mCUDA, "memory", cuda_memory, 0);
    rb_define_module_function(mgc_mCUDA, "release_memory", cuda_release_memory, 0);
}
