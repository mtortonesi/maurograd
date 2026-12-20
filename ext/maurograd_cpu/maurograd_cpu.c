/* Entry point of the maurograd_cpu extension: Maurograd::CPU (kernels, as
 * module functions) and Maurograd::CPU::Array. No Numo: the arrays and
 * kernels are our own, BLAS and LAPACK are called directly. */
#include "mg_cpu.h"

void Init_maurograd_cpu(void)
{
    VALUE mMaurograd = rb_define_module("Maurograd");
    mg_mCPU = rb_define_module_under(mMaurograd, "CPU");
    mg_cArray = rb_define_class_under(mg_mCPU, "Array", rb_cObject);

    mg_init_array();
    mg_init_iter();
    mg_init_elementwise();
    mg_init_reduce();
    mg_init_shape();
    mg_init_linalg();
    mg_init_nn();
    mg_init_random();
    mg_init_kernel();
}
