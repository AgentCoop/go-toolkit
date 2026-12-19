#pragma once
#include <float.h>
template<class T> __device__ bool fusedFinite(T v){return isfinite(numericReal(v))&&isfinite(numericImag(v));}
template<class T> __device__ void finiteBlocks(I n,const T* x,I xs,I* out){
 unsigned t=threadIdx.x;int ok=1;
 for(I i=(I)blockIdx.x*blockDim.x+t;i<n;i+=(I)gridDim.x*blockDim.x) if(!fusedFinite(x[i*xs])){ok=0;break;}
 int all=__syncthreads_and(ok);
 if(t==0)out[blockIdx.x]=all;
}
#define FINITE(T,S) extern "C" __global__ void fused_finite_##S(PARAMS(double)){finiteBlocks(inner,PTR(T,x),xs,PTR(I,y));}
FINITE(float,f32)
FINITE(double,f64)
FINITE(BLASComplex<float>,c64)
FINITE(BLASComplex<double>,c128)
#undef FINITE
extern "C" __global__ void fused_finite_merge(PARAMS(double)){
 unsigned t=threadIdx.x;int ok=1;
 for(I i=t;i<inner;i+=blockDim.x)ok&=PTR(I,x)[i]!=0;
 int all=__syncthreads_and(ok);
 if(!t)*PTR(I,y)=all;
}
template<class T> __device__ void weightedBlocks(I n,const T*a,I as,const T*b,I bs,const T*r,I rs,const T*atol,I ts,double rtol,double*out){
 __shared__ double v[256];unsigned t=threadIdx.x;double q=0;
 for(I i=(I)blockIdx.x*blockDim.x+t;i<n;i+=(I)gridDim.x*blockDim.x){
  double av=a[i*as],bv=b[i*bs],rv=r[i*rs],tv=atol[i*ts];
  if(!isfinite(av)||!isfinite(bv)||!isfinite(rv)||!isfinite(tv)||tv<0){q=INFINITY;break;}
  double scale=tv+rtol*fmax(fabs(av),fabs(bv));if(isinf(scale))scale=DBL_MAX;
  double value=fabs(rv)/scale;if(!isfinite(value)){q=INFINITY;break;}
  q=fmax(q,value);
 }
 v[t]=q;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j)v[t]=fmax(v[t],v[t+j]);__syncthreads();}
 if(!t)out[blockIdx.x]=v[0];
}
#define WEIGHTED(T,S) extern "C" __global__ void fused_weighted_##S(PARAMS(double)){weightedBlocks(inner,PTR(T,x),xs,PTR(T,aux),rs,PTR(T,offsets),cs,PTR(T,indices),br,alpha,PTR(double,y));}
WEIGHTED(float,f32)
WEIGHTED(double,f64)
#undef WEIGHTED
extern "C" __global__ void fused_weighted_merge(PARAMS(double)){
 __shared__ double v[256];unsigned t=threadIdx.x;double q=0;
 for(I i=t;i<inner;i+=blockDim.x)q=fmax(q,PTR(double,x)[i]);
 v[t]=q;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j)v[t]=fmax(v[t],v[t+j]);__syncthreads();}
 if(!t)*PTR(double,y)=v[0];
}
