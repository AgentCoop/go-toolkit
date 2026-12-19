#pragma once

#define L3_SOLVE_ENTRIES(T,S) \
extern "C" __global__ void l3_trsm_##S(BLAS_PARAMS){l3Triangular<T,true>(BLAS_ARGS);}
