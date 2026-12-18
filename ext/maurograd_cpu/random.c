/* Random numbers: Philox4x32-10 (Salmon et al., "Parallel random numbers:
 * as easy as 1, 2, 3", SC 2011), a counter-based generator. A draw of n
 * values from key k at counter c uses the blocks philox(c, k), philox(c +
 * 1, k), ..., each four 32-bit words, and the generator's next counter is
 * c plus the number of blocks used. The counter is the block's first two
 * words (low, high); the other two are 0. From each block:
 *
 *   uniform f32, bernoulli: 4 values, word w giving (w >> 8) 2^-24
 *   uniform f64:            2 values, words (a, b) giving
 *                           ((a >> 5) 2^26 + (b >> 6)) 2^-53
 *   normal (f32 and f64):   2 values, by Box-Muller in double from the two
 *                           f64 uniforms u1, u2 of the block:
 *                           sqrt(-2 log(1 - u1)) (cos, sin)(2 pi u2)
 *
 * bernoulli(p) is 1 where the uniform is < p, else 0. Counters wrap
 * around at 2**64. The Ruby backend
 * implements the same rules, so the same seed gives the same values. */
#include "mg_cpu.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u

static inline void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1)
{
    for (int r = 0; r < 10; r++) {
        if (r > 0) { k0 += PHILOX_W0; k1 += PHILOX_W1; }
        const uint64_t p0 = (uint64_t)PHILOX_M0 * c[0], p1 = (uint64_t)PHILOX_M1 * c[2];
        const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        const uint32_t c1 = c[1], c3 = c[3];
        c[0] = hi1 ^ c1 ^ k0;
        c[1] = lo1;
        c[2] = hi0 ^ c3 ^ k1;
        c[3] = lo0;
    }
}

static inline void block(uint64_t ctr, uint64_t key, uint32_t out[4])
{
    out[0] = (uint32_t)ctr;
    out[1] = (uint32_t)(ctr >> 32);
    out[2] = 0;
    out[3] = 0;
    philox4x32_10(out, (uint32_t)key, (uint32_t)(key >> 32));
}

static inline double u24(uint32_t w) { return (double)(w >> 8) * (1.0 / 16777216.0); }

static inline double u53(uint32_t a, uint32_t b)
{
    return ((double)(a >> 5) * 67108864.0 + (double)(b >> 6)) * (1.0 / 9007199254740992.0);
}

static uint64_t to_u64(VALUE v, const char *name)
{
    if (!RB_INTEGER_TYPE_P(v)) rb_raise(rb_eTypeError, "%s must be an Integer", name);
    VALUE limit = rb_funcall(INT2FIX(1), rb_intern("<<"), 1, INT2FIX(64));
    if (RTEST(rb_funcall(v, '<', 1, INT2FIX(0))) || RTEST(rb_funcall(v, rb_intern(">="), 1, limit)))
        rb_raise(rb_eArgError, "%s must be in 0...2**64", name);
    return NUM2ULL(v);
}

enum { K_UNIFORM, K_NORMAL, K_BERNOULLI };

/* CPU.random(kind, shape, dtype, key, counter, p = nil): [values,
 * next_counter], kind :uniform, :normal or :bernoulli (with p). */
static VALUE cpu_random(int argc, VALUE *argv, VALUE mod)
{
    VALUE vkind, vshape, vdtype, vkey, vctr, vp;
    rb_scan_args(argc, argv, "51", &vkind, &vshape, &vdtype, &vkey, &vctr, &vp);
    int kind;
    if (vkind == ID2SYM(rb_intern("uniform"))) kind = K_UNIFORM;
    else if (vkind == ID2SYM(rb_intern("normal"))) kind = K_NORMAL;
    else if (vkind == ID2SYM(rb_intern("bernoulli"))) kind = K_BERNOULLI;
    else rb_raise(rb_eArgError, "unknown distribution %" PRIsVALUE, vkind);
    const mg_dtype dtype = mg_dtype_from_sym(vdtype);
    if (!mg_is_float(dtype)) rb_raise(rb_eArgError, "random: needs f32 or f64");
    double p = 0.0;
    if (kind == K_BERNOULLI) {
        p = NUM2DBL(vp);
        if (!(p >= 0.0 && p <= 1.0)) rb_raise(rb_eArgError, "p must be in [0, 1], got %g", p);
    } else if (!NIL_P(vp)) {
        rb_raise(rb_eArgError, "p is only for :bernoulli");
    }
    const uint64_t key = to_u64(vkey, "key");
    uint64_t ctr = to_u64(vctr, "counter");

    ssize_t shape[MG_MAXDIM];
    const int ndim = mg_parse_shape(vshape, shape);
    VALUE vout = mg_new(dtype, ndim, shape);
    mg_array *out = mg_get(vout);
    const size_t n = out->size;
    float *f = dtype == MG_F32 ? mg_data(out) : NULL;
    double *d = dtype == MG_F64 ? mg_data(out) : NULL;
    uint32_t w[4];
    size_t i = 0;

    if (kind == K_NORMAL) {
        while (i < n) {
            block(ctr++, key, w);
            const double r = sqrt(-2.0 * log(1.0 - u53(w[0], w[1])));
            const double t = 2.0 * M_PI * u53(w[2], w[3]);
            const double z[2] = { r * cos(t), r * sin(t) };
            for (int j = 0; j < 2 && i < n; j++, i++) {
                if (f) f[i] = (float)z[j];
                else d[i] = z[j];
            }
        }
    } else if (kind == K_UNIFORM && d) {
        while (i < n) {
            block(ctr++, key, w);
            d[i++] = u53(w[0], w[1]);
            if (i < n) d[i++] = u53(w[2], w[3]);
        }
    } else {
        const int bern = kind == K_BERNOULLI;
        while (i < n) {
            block(ctr++, key, w);
            for (int j = 0; j < 4 && i < n; j++, i++) {
                const double u = u24(w[j]);
                const double v = bern ? (u < p ? 1.0 : 0.0) : u;
                if (f) f[i] = (float)v;
                else d[i] = v;
            }
        }
    }
    return rb_assoc_new(vout, ULL2NUM(ctr));
}

/* CPU.philox4x32(counter_words, key_words): the 4 words of the block of
 * the 4-word counter under the 2-word key, for known-answer tests. */
static VALUE cpu_philox4x32(VALUE mod, VALUE vctr, VALUE vkey)
{
    Check_Type(vctr, T_ARRAY);
    Check_Type(vkey, T_ARRAY);
    if (RARRAY_LEN(vctr) != 4 || RARRAY_LEN(vkey) != 2) rb_raise(rb_eArgError, "needs 4 counter words and 2 key words");
    uint32_t c[4];
    for (int i = 0; i < 4; i++) c[i] = (uint32_t)NUM2ULONG(rb_ary_entry(vctr, i));
    philox4x32_10(c, (uint32_t)NUM2ULONG(rb_ary_entry(vkey, 0)), (uint32_t)NUM2ULONG(rb_ary_entry(vkey, 1)));
    VALUE res = rb_ary_new_capa(4);
    for (int i = 0; i < 4; i++) rb_ary_push(res, ULONG2NUM(c[i]));
    return res;
}

void mg_init_random(void)
{
    rb_define_module_function(mg_mCPU, "random", cpu_random, -1);
    rb_define_module_function(mg_mCPU, "philox4x32", cpu_philox4x32, 2);
}
