#pragma once
// Non-classical updates used by the legacy vector and scalar wrappers.
#define L1_COMPLEX_EXT(T,S) \
extern "C" __global__ void l1_fill_##S(BLAS_PARAMS){T a=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));LOOP{PTR(T,y)[i*ys]=a;}} \
extern "C" __global__ void l1_axpby_##S(BLAS_PARAMS){T a=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets)),b=BLASTraits<T>::coefficient(beta,__longlong_as_double((I)indices));LOOP{PTR(T,y)[i*ys]=a*PTR(T,x)[i*xs]+b*PTR(T,y)[i*ys];}} \
extern "C" __global__ void l1_scale_scalar_##S(BLAS_PARAMS){T a=*PTR(T,aux);LOOP{PTR(T,y)[i*ys]=a*PTR(T,y)[i*ys];}} \
extern "C" __global__ void l1_axpy_scalar_##S(BLAS_PARAMS){T a=*PTR(T,aux);LOOP{PTR(T,y)[i*ys]=PTR(T,y)[i*ys]+a*PTR(T,x)[i*xs];}}
L1_COMPLEX_EXT(BLASComplex<float>,c64)
L1_COMPLEX_EXT(BLASComplex<double>,c128)
#undef L1_COMPLEX_EXT
