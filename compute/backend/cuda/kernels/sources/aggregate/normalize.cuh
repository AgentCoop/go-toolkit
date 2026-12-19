#pragma once

// Scale before squaring and normalize in two divisions, so even a norm
// whose true magnitude exceeds the output dtype can be normalized.
#define NORMALIZE(T,S) \
extern "C" __global__ void normalize_##S(PARAMS(T)){ \
 __shared__ double a[256];__shared__ int flags[256];unsigned t=threadIdx.x;double m=0;int fl=0; \
 for(I i=t;i<inner;i+=blockDim.x){double u=fabs((double)PTR(T,y)[i*ys]);if(isnan(u))fl|=1;else if(isinf(u))fl|=2;else m=fmax(m,u);} \
 a[t]=m;flags[t]=fl;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j){a[t]=fmax(a[t],a[t+j]);flags[t]|=flags[t+j];}__syncthreads();} \
 double scale=a[0];int f=flags[0];__syncthreads(); \
 if(f){double denom=(f&1)?NAN:INFINITY;for(I i=t;i<inner;i+=blockDim.x)PTR(T,y)[i*ys]=(T)((double)PTR(T,y)[i*ys]/denom);return;} \
 if(scale==0)return;double sum=0;for(I i=t;i<inner;i+=blockDim.x){double v=(double)PTR(T,y)[i*ys]/scale;sum+=v*v;} \
 a[t]=sum;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j)a[t]+=a[t+j];__syncthreads();} \
 double root=sqrt(a[0]);for(I i=t;i<inner;i+=blockDim.x)PTR(T,y)[i*ys]=(T)(((double)PTR(T,y)[i*ys]/scale)/root);}
NORMALIZE(float,f32)
NORMALIZE(double,f64)
