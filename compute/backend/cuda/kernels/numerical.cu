// Reference numerical kernels. Generated PTX is embedded, with no toolkit
// required at runtime. All entries use the existing vector launch ABI.
#include <math.h>
#include <stdint.h>
using U = unsigned long long;
using I = long long;
#define PARAMS(T) I n,U y,I ys,U x,I xs,T alpha,T beta,U aux,I cols,I rs,I cs,I inner,I br,I bc,U offsets,U indices
#define LOOP for(I i=(I)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(I)gridDim.x*blockDim.x)
#define PTR(T,p) reinterpret_cast<T*>(p)
#define TRANSFORM(T,S,NAME,EXPR) extern "C" __global__ void NAME##_##S(PARAMS(T)) { LOOP {double v=(double)PTR(T,x)[i*xs]; PTR(T,y)[i*ys]=(T)(EXPR);}}
#define MATH(T,S) \
 TRANSFORM(T,S,abs,fabs(v)) \
 TRANSFORM(T,S,sqrt,sqrt(v)) \
 TRANSFORM(T,S,exp,exp(v)) \
 TRANSFORM(T,S,log,log(v)) \
 TRANSFORM(T,S,reciprocal,1.0/v) \
 TRANSFORM(T,S,pow,pow(v,(double)alpha)) \
 TRANSFORM(T,S,clamp,v<alpha?alpha:(v>beta?beta:v))
MATH(float,f32)
MATH(double,f64)

extern "C" __global__ void convert_f32_f64(PARAMS(double)) {
 LOOP { PTR(double,y)[i*ys]=(double)PTR(float,x)[i*xs]; }
}
extern "C" __global__ void convert_f64_f32(PARAMS(float)) {
 LOOP { PTR(float,y)[i*ys]=(float)PTR(double,x)[i*xs]; }
}

__device__ U mix64(U v) { v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;return v^(v>>31); }
const U step64=0x9e3779b97f4a7c15ULL;
#define RANDOM(T,S,BITS,SHIFT) \
extern "C" __global__ void uniform_##S(PARAMS(T)) { LOOP {U a=mix64(offsets+step64*((U)i+1));PTR(T,y)[i*ys]=(T)((double)(a>>SHIFT)*BITS);}} \
extern "C" __global__ void normal_##S(PARAMS(T)) { LOOP {U a=mix64(offsets+step64*(2*(U)i+1));U b=mix64(offsets+step64*(2*(U)i+2));double u=((double)(a>>11)+1.0)*0x1p-53;double v=(double)(b>>11)*0x1p-53;PTR(T,y)[i*ys]=(T)(sqrt(-2.0*log(u))*cos(6.2831853071795864769*v));}}
RANDOM(float,f32,0x1p-24,40)
RANDOM(double,f64,0x1p-53,11)

// Checked indexed operations use a single thread as a deterministic
// reference path: all indices are validated before any output is written.
#define INDEXED(T,S,NAME,SCATTER) \
extern "C" __global__ void NAME##_##S(PARAMS(T)) { \
 if(blockIdx.x||threadIdx.x) return; int* status=PTR(int,aux); *status=0; \
 const int* idx=PTR(const int,indices); for(I i=0;i<inner;i++){I j=idx[i*rs]; if(j<0||j>=cols){*status=1;return;}} \
 for(I i=0;i<inner;i++){I j=idx[i*rs];if(SCATTER)PTR(T,y)[j*ys]=PTR(T,x)[i*xs];else PTR(T,y)[i*ys]=PTR(T,x)[j*xs];}}
INDEXED(float,f32,gather,false)
INDEXED(double,f64,gather,false)
INDEXED(float,f32,scatter,true)
INDEXED(double,f64,scatter,true)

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

#define DIAGONAL(T,S) \
extern "C" __global__ void diagonal_##S(PARAMS(T)){ \
 const int* off=PTR(const int,offsets);const int* idx=PTR(const int,indices); \
 LOOP {T v=0;for(int j=off[i];j<off[i+1];j++){if(idx[j]==i){v=PTR(T,x)[j*xs];break;}}PTR(T,y)[i*ys]=v;}}
DIAGONAL(float,f32)
DIAGONAL(double,f64)

// Reference sparse triangular solve; missing/zero non-unit diagonals
// return a status without mutating the RHS. Structure is canonical CSR.
#define TRSV(T,S) \
extern "C" __global__ void sparse_trsv_##S(PARAMS(T)){ \
 if(blockIdx.x||threadIdx.x)return;int* status=PTR(int,aux);*status=0; \
 const int* off=PTR(const int,offsets);const int* idx=PTR(const int,indices);const T* v=PTR(const T,x);T* rhs=PTR(T,y); \
 if(!br){for(I i=0;i<inner;i++){T diag=0;for(int j=off[i];j<off[i+1];j++)if(idx[j]==i){diag=v[j*xs];break;}if(diag==0){*status=1;return;}}} \
 for(I k=0;k<inner;k++){I i=cols?inner-1-k:k;T sum=rhs[i*ys],diag=1;for(int j=off[i];j<off[i+1];j++){I c=idx[j];if(c==i&&!br)diag=v[j*xs];else if((!cols&&c<i)||(cols&&c>i))sum-=v[j*xs]*rhs[c*ys];}rhs[i*ys]=sum/diag;}}
TRSV(float,f32)
TRSV(double,f64)

#include "level3.cuh"
