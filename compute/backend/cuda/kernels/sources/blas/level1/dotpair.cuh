#pragma once

// Exactly one 256-thread block. A pair of shared reductions consumes the
// common input once, and writes two resident results even for empty inputs.
#define DOTPAIR(T,S) \
extern "C" __global__ void dotpair_##S(PARAMS(T)){ \
 __shared__ T a[256],b[256];unsigned t=threadIdx.x;T p=0,q=0; \
 for(I i=t;i<inner;i+=blockDim.x){T u=PTR(T,x)[i*xs];p+=u*PTR(T,aux)[i*rs];q+=u*PTR(T,offsets)[i*cs];} \
 a[t]=p;b[t]=q;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j){a[t]+=a[t+j];b[t]+=b[t+j];}__syncthreads();} \
 if(t==0){PTR(T,y)[0]=a[0];PTR(T,y)[ys]=b[0];}}
DOTPAIR(float,f32)
DOTPAIR(double,f64)
