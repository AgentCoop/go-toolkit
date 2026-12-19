#pragma once

// One validation lane checks every non-unit diagonal before any RHS is
// changed. The following solve launches independent lanes on the same queue.
template<class T> __device__ void l3TriCheck(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    int* status=PTR(int,aux);*status=0;
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    if(!(al==T{})&&!(flags&L3Unit)){
        const T* a=PTR(T,x);
        for(I i=0;i<inner;i++)if(a[i*xs+i*rs]==T{}){*status=1;return;}
    }
}

#define L3_VALIDATION_ENTRIES(T,S) \
extern "C" __global__ void l3_tri_check_##S(BLAS_PARAMS){l3TriCheck<T>(BLAS_ARGS);}
