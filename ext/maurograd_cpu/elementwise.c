/* Elementwise kernels: unary math, binary arithmetic and comparisons with
 * broadcasting, casts, and the Array's Ruby operators. Inner loops have a
 * contiguous fast path (and a scalar one for binary ops) the compiler
 * vectorizes; on macOS, contiguous float math goes through vForce. */
#include "mg_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <limits.h>
#ifdef MAUROGRAD_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

typedef struct { const char *name; int float_only; mg_loop loops[3]; } mg_kernel;

/* ---------- loop generators ---------- */

#define UNARY_LOOP(fname, T, EXPR)                                                                   \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                                \
        (void)aux;                                                                                   \
        if (is[0] == (ssize_t)sizeof(T) && os == (ssize_t)sizeof(T)) {                               \
            const T *restrict xs = (const T *)in[0];                                                 \
            T *restrict ys = (T *)out;                                                               \
            for (size_t i = 0; i < n; i++) { T v = xs[i]; ys[i] = (EXPR); }                          \
        } else {                                                                                     \
            const char *p = in[0];                                                                   \
            for (size_t i = 0; i < n; i++, p += is[0], out += os) { T v = *(const T *)p; *(T *)out = (EXPR); } \
        }                                                                                            \
    }

#define BINARY_LOOP(fname, T, EXPR)                                                                  \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                                \
        (void)aux;                                                                                   \
        const ssize_t sz = (ssize_t)sizeof(T);                                                       \
        if (os == sz && is[0] == sz && is[1] == sz) {                                                \
            const T *restrict as = (const T *)in[0], *restrict bs = (const T *)in[1];                \
            T *restrict ys = (T *)out;                                                               \
            for (size_t i = 0; i < n; i++) { T a = as[i], b = bs[i]; ys[i] = (EXPR); }               \
        } else if (os == sz && is[0] == sz && is[1] == 0) {                                          \
            const T *restrict as = (const T *)in[0];                                                 \
            const T b = *(const T *)in[1];                                                           \
            T *restrict ys = (T *)out;                                                               \
            for (size_t i = 0; i < n; i++) { T a = as[i]; ys[i] = (EXPR); }                          \
        } else if (os == sz && is[0] == 0 && is[1] == sz) {                                          \
            const T a = *(const T *)in[0];                                                           \
            const T *restrict bs = (const T *)in[1];                                                 \
            T *restrict ys = (T *)out;                                                               \
            for (size_t i = 0; i < n; i++) { T b = bs[i]; ys[i] = (EXPR); }                          \
        } else {                                                                                     \
            const char *pa = in[0], *pb = in[1];                                                     \
            for (size_t i = 0; i < n; i++, pa += is[0], pb += is[1], out += os) {                    \
                T a = *(const T *)pa, b = *(const T *)pb;                                            \
                *(T *)out = (EXPR);                                                                  \
            }                                                                                        \
        }                                                                                            \
    }

/* ---------- unary ---------- */

UNARY_LOOP(neg_f32, float, -v)
UNARY_LOOP(neg_f64, double, -v)
UNARY_LOOP(neg_i32, int32_t, (int32_t)(0u - (uint32_t)v))
UNARY_LOOP(abs_f32, float, fabsf(v))
UNARY_LOOP(abs_f64, double, fabs(v))
UNARY_LOOP(abs_i32, int32_t, v < 0 ? (int32_t)(0u - (uint32_t)v) : v)
UNARY_LOOP(exp_f64, double, exp(v))
UNARY_LOOP(log_f64, double, log(v))
UNARY_LOOP(log1p_f64, double, log1p(v))
UNARY_LOOP(sqrt_f64, double, sqrt(v))
UNARY_LOOP(tanh_f64, double, tanh(v))
UNARY_LOOP(logistic_f64, double, 1.0 / (1.0 + exp(-v)))
/* sin and cos through libm in every layout (not vForce): generated
 * kernels compute the same with no rule for when. */
UNARY_LOOP(sin_f32, float, sinf(v))
UNARY_LOOP(sin_f64, double, sin(v))
UNARY_LOOP(cos_f32, float, cosf(v))
UNARY_LOOP(cos_f64, double, cos(v))
/* NaN gives 0, as the comparison is false. */
UNARY_LOOP(relu_f32, float, v > 0.0f ? v : 0.0f)
UNARY_LOOP(relu_f64, double, v > 0.0 ? v : 0.0)
UNARY_LOOP(exp_f32s, float, expf(v))
UNARY_LOOP(log_f32s, float, logf(v))
UNARY_LOOP(log1p_f32s, float, log1pf(v))
UNARY_LOOP(sqrt_f32s, float, sqrtf(v))
UNARY_LOOP(tanh_f32s, float, tanhf(v))
UNARY_LOOP(logistic_f32s, float, 1.0f / (1.0f + expf(-v)))

#ifdef MAUROGRAD_USE_ACCELERATE
/* Contiguous f32 runs through vForce, in chunks of at most INT_MAX. */
#define VFORCE_LOOP(fname, scalar_loop, CALL)                                                        \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                                \
        if (is[0] != 4 || os != 4) { scalar_loop(n, in, is, out, os, aux); return; }                \
        const float *x = (const float *)in[0];                                                       \
        float *y = (float *)out;                                                                     \
        for (size_t start = 0; start < n; start += INT_MAX) {                                        \
            const int len = (int)((n - start) < (size_t)INT_MAX ? (n - start) : (size_t)INT_MAX);    \
            CALL;                                                                                    \
        }                                                                                            \
    }
VFORCE_LOOP(exp_f32, exp_f32s, vvexpf(y + start, x + start, &len))
VFORCE_LOOP(log_f32, log_f32s, vvlogf(y + start, x + start, &len))
VFORCE_LOOP(log1p_f32, log1p_f32s, vvlog1pf(y + start, x + start, &len))
VFORCE_LOOP(sqrt_f32, sqrt_f32s, vvsqrtf(y + start, x + start, &len))
VFORCE_LOOP(tanh_f32, tanh_f32s, vvtanhf(y + start, x + start, &len))
VFORCE_LOOP(logistic_f32, logistic_f32s,
            {
                for (int i = 0; i < len; i++) y[start + i] = -x[start + i];
                vvexpf(y + start, y + start, &len);
                for (int i = 0; i < len; i++) y[start + i] = 1.0f / (1.0f + y[start + i]);
            })
#else
#define exp_f32 exp_f32s
#define log_f32 log_f32s
#define log1p_f32 log1p_f32s
#define sqrt_f32 sqrt_f32s
#define tanh_f32 tanh_f32s
#define logistic_f32 logistic_f32s
#endif

static const mg_kernel k_neg = { "neg", 0, { neg_f32, neg_f64, neg_i32 } };
static const mg_kernel k_abs = { "abs", 0, { abs_f32, abs_f64, abs_i32 } };
static const mg_kernel k_exp = { "exp", 1, { exp_f32, exp_f64, NULL } };
static const mg_kernel k_log = { "log", 1, { log_f32, log_f64, NULL } };
static const mg_kernel k_log1p = { "log1p", 1, { log1p_f32, log1p_f64, NULL } };
static const mg_kernel k_sqrt = { "sqrt", 1, { sqrt_f32, sqrt_f64, NULL } };
static const mg_kernel k_tanh = { "tanh", 1, { tanh_f32, tanh_f64, NULL } };
static const mg_kernel k_logistic = { "logistic", 1, { logistic_f32, logistic_f64, NULL } };
static const mg_kernel k_relu = { "relu", 1, { relu_f32, relu_f64, NULL } };
static const mg_kernel k_sin = { "sin", 1, { sin_f32, sin_f64, NULL } };
static const mg_kernel k_cos = { "cos", 1, { cos_f32, cos_f64, NULL } };

static void dtype_check(const mg_kernel *k, mg_dtype dtype)
{
    if (k->float_only && !mg_is_float(dtype))
        rb_raise(rb_eArgError, "%s needs f32 or f64, got %" PRIsVALUE, k->name, rb_sym2str(mg_dtype_sym(dtype)));
}

static VALUE run_unary(const mg_kernel *k, VALUE vx)
{
    mg_array *x = mg_get(vx);
    dtype_check(k, x->dtype);
    VALUE vy = mg_new(x->dtype, x->ndim, x->shape);
    mg_iterate(1, &x, mg_get(vy), k->loops[x->dtype], NULL);
    RB_GC_GUARD(vx);
    return vy;
}

#define UNARY_FN(op) static VALUE cpu_##op(VALUE mod, VALUE x) { return run_unary(&k_##op, x); }
UNARY_FN(neg)
UNARY_FN(abs)
UNARY_FN(exp)
UNARY_FN(log)
UNARY_FN(log1p)
UNARY_FN(sqrt)
UNARY_FN(tanh)
UNARY_FN(logistic)
UNARY_FN(relu)
UNARY_FN(sin)
UNARY_FN(cos)

/* x ** exponent, a number: v*v for 2, else pow. */
typedef struct { double e; } pow_aux;

static void pow_f32(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux)
{
    const float e = (float)((const pow_aux *)aux)->e;
    const char *p = in[0];
    if (e == 2.0f) for (size_t i = 0; i < n; i++, p += is[0], out += os) { float v = *(const float *)p; *(float *)out = v * v; }
    else for (size_t i = 0; i < n; i++, p += is[0], out += os) *(float *)out = powf(*(const float *)p, e);
}

static void pow_f64(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux)
{
    const double e = ((const pow_aux *)aux)->e;
    const char *p = in[0];
    if (e == 2.0) for (size_t i = 0; i < n; i++, p += is[0], out += os) { double v = *(const double *)p; *(double *)out = v * v; }
    else for (size_t i = 0; i < n; i++, p += is[0], out += os) *(double *)out = pow(*(const double *)p, e);
}

static VALUE cpu_pow(VALUE mod, VALUE vx, VALUE vexp)
{
    mg_array *x = mg_get(vx);
    if (!mg_is_float(x->dtype)) rb_raise(rb_eArgError, "pow needs f32 or f64, got i32");
    pow_aux aux = { NUM2DBL(vexp) };
    VALUE vy = mg_new(x->dtype, x->ndim, x->shape);
    mg_iterate(1, &x, mg_get(vy), x->dtype == MG_F32 ? pow_f32 : pow_f64, &aux);
    RB_GC_GUARD(vx);
    return vy;
}

/* ---------- binary ---------- */

#define MAXV(a, b) (((a) > (b) || (a) != (a)) ? (a) : (b))
#define MINV(a, b) (((a) < (b) || (a) != (a)) ? (a) : (b))

BINARY_LOOP(add_f32, float, a + b)
BINARY_LOOP(add_f64, double, a + b)
BINARY_LOOP(add_i32, int32_t, (int32_t)((uint32_t)a + (uint32_t)b))
BINARY_LOOP(sub_f32, float, a - b)
BINARY_LOOP(sub_f64, double, a - b)
BINARY_LOOP(sub_i32, int32_t, (int32_t)((uint32_t)a - (uint32_t)b))
BINARY_LOOP(mul_f32, float, a * b)
BINARY_LOOP(mul_f64, double, a * b)
BINARY_LOOP(mul_i32, int32_t, (int32_t)((uint32_t)a * (uint32_t)b))
BINARY_LOOP(div_f32, float, a / b)
BINARY_LOOP(div_f64, double, a / b)
BINARY_LOOP(maximum_f32, float, MAXV(a, b))
BINARY_LOOP(maximum_f64, double, MAXV(a, b))
BINARY_LOOP(maximum_i32, int32_t, (a > b ? a : b))
BINARY_LOOP(minimum_f32, float, MINV(a, b))
BINARY_LOOP(minimum_f64, double, MINV(a, b))
BINARY_LOOP(minimum_i32, int32_t, (a < b ? a : b))
/* The activations' gradients, a the incoming gradient: relu's from x (a
 * select of loaded values, not a branch, so that it vectorizes), tanh's
 * and the logistic function's from their output y. */
BINARY_LOOP(relu_grad_f32, float, b > 0.0f ? a : 0.0f)
BINARY_LOOP(relu_grad_f64, double, b > 0.0 ? a : 0.0)
BINARY_LOOP(tanh_grad_f32, float, a * (1.0f - b * b))
BINARY_LOOP(tanh_grad_f64, double, a * (1.0 - b * b))
BINARY_LOOP(logistic_grad_f32, float, a * (b * (1.0f - b)))
BINARY_LOOP(logistic_grad_f64, double, a * (b * (1.0 - b)))
BINARY_LOOP(greater_f32, float, (float)(a > b))
BINARY_LOOP(greater_f64, double, (double)(a > b))
BINARY_LOOP(greater_i32, int32_t, (int32_t)(a > b))
BINARY_LOOP(greater_equal_f32, float, (float)(a >= b))
BINARY_LOOP(greater_equal_f64, double, (double)(a >= b))
BINARY_LOOP(greater_equal_i32, int32_t, (int32_t)(a >= b))

static const mg_kernel k_add = { "add", 0, { add_f32, add_f64, add_i32 } };
static const mg_kernel k_sub = { "sub", 0, { sub_f32, sub_f64, sub_i32 } };
static const mg_kernel k_mul = { "mul", 0, { mul_f32, mul_f64, mul_i32 } };
static const mg_kernel k_div = { "div", 1, { div_f32, div_f64, NULL } };
static const mg_kernel k_maximum = { "maximum", 0, { maximum_f32, maximum_f64, maximum_i32 } };
static const mg_kernel k_minimum = { "minimum", 0, { minimum_f32, minimum_f64, minimum_i32 } };
static const mg_kernel k_relu_grad = { "relu_grad", 1, { relu_grad_f32, relu_grad_f64, NULL } };
static const mg_kernel k_tanh_grad = { "tanh_grad", 1, { tanh_grad_f32, tanh_grad_f64, NULL } };
static const mg_kernel k_logistic_grad = { "logistic_grad", 1, { logistic_grad_f32, logistic_grad_f64, NULL } };
static const mg_kernel k_greater = { "greater", 0, { greater_f32, greater_f64, greater_i32 } };
static const mg_kernel k_greater_equal = { "greater_equal", 0, { greater_equal_f32, greater_equal_f64, greater_equal_i32 } };

/* a op b, broadcasting; a number takes the other operand's dtype. */
static VALUE run_binary(const mg_kernel *k, VALUE va, VALUE vb)
{
    if (!mg_is_array(va) && !mg_is_array(vb))
        rb_raise(rb_eTypeError, "%s needs at least one Maurograd::CPU::Array", k->name);
    if (!mg_is_array(va)) va = mg_scalar(va, mg_get(vb)->dtype);
    if (!mg_is_array(vb)) vb = mg_scalar(vb, mg_get(va)->dtype);
    mg_array *ins[2] = { mg_get(va), mg_get(vb) };
    if (ins[0]->dtype != ins[1]->dtype)
        rb_raise(rb_eArgError, "%s: dtypes differ: %" PRIsVALUE ", %" PRIsVALUE, k->name,
                 rb_sym2str(mg_dtype_sym(ins[0]->dtype)), rb_sym2str(mg_dtype_sym(ins[1]->dtype)));
    dtype_check(k, ins[0]->dtype);
    ssize_t shape[MG_MAXDIM];
    int ndim = mg_broadcast_shape(ins[0], ins[1], shape);
    VALUE vy = mg_new(ins[0]->dtype, ndim, shape);
    mg_iterate(2, ins, mg_get(vy), k->loops[ins[0]->dtype], NULL);
    RB_GC_GUARD(va);
    RB_GC_GUARD(vb);
    return vy;
}

#define BINARY_FN(op) static VALUE cpu_##op(VALUE mod, VALUE a, VALUE b) { return run_binary(&k_##op, a, b); }
BINARY_FN(add)
BINARY_FN(sub)
BINARY_FN(mul)
BINARY_FN(div)
BINARY_FN(maximum)
BINARY_FN(minimum)
BINARY_FN(relu_grad)
BINARY_FN(tanh_grad)
BINARY_FN(logistic_grad)
BINARY_FN(greater)
BINARY_FN(greater_equal)

/* ---------- casts ---------- */

#define CAST_LOOP(fname, S, D, EXPR)                                                                 \
    static void fname(size_t n, char **in, const ssize_t *is, char *out, ssize_t os, const void *aux) \
    {                                                                                                \
        (void)aux;                                                                                   \
        const char *p = in[0];                                                                       \
        for (size_t i = 0; i < n; i++, p += is[0], out += os) { S v = *(const S *)p; *(D *)out = (EXPR); } \
    }

/* Floats to i32 truncate toward zero; out-of-range values and NaN give
 * INT32_MIN (as on most hardware), without undefined behaviour. */
#define TO_I32(v) ((v) >= -2147483648.0 && (v) < 2147483648.0 ? (int32_t)(v) : INT32_MIN)

CAST_LOOP(cast_f32_f32, float, float, v)
CAST_LOOP(cast_f32_f64, float, double, (double)v)
CAST_LOOP(cast_f32_i32, float, int32_t, TO_I32((double)v))
CAST_LOOP(cast_f64_f32, double, float, (float)v)
CAST_LOOP(cast_f64_f64, double, double, v)
CAST_LOOP(cast_f64_i32, double, int32_t, TO_I32(v))
CAST_LOOP(cast_i32_f32, int32_t, float, (float)v)
CAST_LOOP(cast_i32_f64, int32_t, double, (double)v)
CAST_LOOP(cast_i32_i32, int32_t, int32_t, v)

static const mg_loop cast_loops[3][3] = {
    { cast_f32_f32, cast_f32_f64, cast_f32_i32 },
    { cast_f64_f32, cast_f64_f64, cast_f64_i32 },
    { cast_i32_f32, cast_i32_f64, cast_i32_i32 },
};

/* CPU.cast(x, dtype): a new array (a copy even for the same dtype). */
static VALUE cpu_cast(VALUE mod, VALUE vx, VALUE vdtype)
{
    mg_array *x = mg_get(vx);
    mg_dtype to = mg_dtype_from_sym(vdtype);
    VALUE vy = mg_new(to, x->ndim, x->shape);
    mg_iterate(1, &x, mg_get(vy), cast_loops[x->dtype][to], NULL);
    RB_GC_GUARD(vx);
    return vy;
}

/* CPU.all_finite?(x): no NaN or infinity (always true for i32). */
static VALUE cpu_all_finite_p(VALUE mod, VALUE vx)
{
    mg_array *x = mg_get(vx);
    if (!mg_is_float(x->dtype)) return Qtrue;
    VALUE vc = mg_contiguous_copy(vx);
    mg_array *c = mg_get(vc);
    int ok = 1;
    if (c->dtype == MG_F32) {
        const float *p = mg_data(c);
        float acc = 0.0f;
        for (size_t i = 0; i < c->size; i++) acc += p[i] * 0.0f; /* NaN for NaN or inf */
        ok = acc == 0.0f;
    } else {
        const double *p = mg_data(c);
        double acc = 0.0;
        for (size_t i = 0; i < c->size; i++) acc += p[i] * 0.0;
        ok = acc == 0.0;
    }
    RB_GC_GUARD(vx);
    RB_GC_GUARD(vc);
    return ok ? Qtrue : Qfalse;
}

/* ---------- Ruby operators ---------- */

static VALUE array_add(VALUE self, VALUE other) { return run_binary(&k_add, self, other); }
static VALUE array_sub(VALUE self, VALUE other) { return run_binary(&k_sub, self, other); }
static VALUE array_mul(VALUE self, VALUE other) { return run_binary(&k_mul, self, other); }
static VALUE array_div(VALUE self, VALUE other) { return run_binary(&k_div, self, other); }
static VALUE array_neg(VALUE self) { return run_unary(&k_neg, self); }

static VALUE array_pow(VALUE self, VALUE exponent)
{
    if (!RB_INTEGER_TYPE_P(exponent) && !RB_FLOAT_TYPE_P(exponent))
        rb_raise(rb_eTypeError, "** takes a number, got %" PRIsVALUE, rb_obj_class(exponent));
    return cpu_pow(Qnil, self, exponent);
}

/* 2.0 - a: Ruby asks a to coerce 2.0, then computes scalar - a. */
static VALUE array_coerce(VALUE self, VALUE num)
{
    return rb_assoc_new(mg_scalar(num, mg_get(self)->dtype), self);
}

void mg_init_elementwise(void)
{
    rb_define_module_function(mg_mCPU, "neg", cpu_neg, 1);
    rb_define_module_function(mg_mCPU, "abs", cpu_abs, 1);
    rb_define_module_function(mg_mCPU, "exp", cpu_exp, 1);
    rb_define_module_function(mg_mCPU, "log", cpu_log, 1);
    rb_define_module_function(mg_mCPU, "log1p", cpu_log1p, 1);
    rb_define_module_function(mg_mCPU, "sqrt", cpu_sqrt, 1);
    rb_define_module_function(mg_mCPU, "tanh", cpu_tanh, 1);
    rb_define_module_function(mg_mCPU, "logistic", cpu_logistic, 1);
    rb_define_module_function(mg_mCPU, "relu", cpu_relu, 1);
    rb_define_module_function(mg_mCPU, "sin", cpu_sin, 1);
    rb_define_module_function(mg_mCPU, "cos", cpu_cos, 1);
    rb_define_module_function(mg_mCPU, "pow", cpu_pow, 2);
    rb_define_module_function(mg_mCPU, "add", cpu_add, 2);
    rb_define_module_function(mg_mCPU, "sub", cpu_sub, 2);
    rb_define_module_function(mg_mCPU, "mul", cpu_mul, 2);
    rb_define_module_function(mg_mCPU, "div", cpu_div, 2);
    rb_define_module_function(mg_mCPU, "maximum", cpu_maximum, 2);
    rb_define_module_function(mg_mCPU, "minimum", cpu_minimum, 2);
    rb_define_module_function(mg_mCPU, "relu_grad", cpu_relu_grad, 2);
    rb_define_module_function(mg_mCPU, "tanh_grad", cpu_tanh_grad, 2);
    rb_define_module_function(mg_mCPU, "logistic_grad", cpu_logistic_grad, 2);
    rb_define_module_function(mg_mCPU, "greater", cpu_greater, 2);
    rb_define_module_function(mg_mCPU, "greater_equal", cpu_greater_equal, 2);
    rb_define_module_function(mg_mCPU, "cast", cpu_cast, 2);
    rb_define_module_function(mg_mCPU, "all_finite?", cpu_all_finite_p, 1);

    /* Whether contiguous f32 exp, log, log1p, sqrt, tanh and logistic go
     * through vForce (strided ones through libm), as generated kernels
     * must know to compute what these do. */
#ifdef MAUROGRAD_USE_ACCELERATE
    rb_define_const(mg_mCPU, "VFORCE", Qtrue);
#else
    rb_define_const(mg_mCPU, "VFORCE", Qfalse);
#endif

    rb_define_method(mg_cArray, "+", array_add, 1);
    rb_define_method(mg_cArray, "-", array_sub, 1);
    rb_define_method(mg_cArray, "*", array_mul, 1);
    rb_define_method(mg_cArray, "/", array_div, 1);
    rb_define_method(mg_cArray, "**", array_pow, 1);
    rb_define_method(mg_cArray, "-@", array_neg, 0);
    rb_define_method(mg_cArray, "coerce", array_coerce, 1);
}
