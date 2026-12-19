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

// Complex partials use separate shared components to avoid shared-object
// initialization. DotPair, like the real routine, is unconjugated.
template<class T> __device__ void complexDotPair(T* y,I ys,const T* x,I xs,const T* a,I as,const T* b,I bs,I n){
 __shared__ double pr[256],pi[256],qr[256],qi[256];unsigned t=threadIdx.x;
 T p(0),q(0);for(I i=t;i<n;i+=blockDim.x){T u=x[i*xs];p=p+u*a[i*as];q=q+u*b[i*bs];}
 pr[t]=numericReal(p);pi[t]=numericImag(p);qr[t]=numericReal(q);qi[t]=numericImag(q);__syncthreads();
 for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j){p=BLASTraits<T>::coefficient(pr[t],pi[t])+BLASTraits<T>::coefficient(pr[t+j],pi[t+j]);q=BLASTraits<T>::coefficient(qr[t],qi[t])+BLASTraits<T>::coefficient(qr[t+j],qi[t+j]);pr[t]=numericReal(p);pi[t]=numericImag(p);qr[t]=numericReal(q);qi[t]=numericImag(q);}__syncthreads();}
 if(!t){y[0]=BLASTraits<T>::coefficient(pr[0],pi[0]);y[ys]=BLASTraits<T>::coefficient(qr[0],qi[0]);}
}
#define COMPLEX_DOTPAIR(T,S) extern "C" __global__ void dotpair_##S(PARAMS(double)){complexDotPair(PTR(T,y),ys,PTR(T,x),xs,PTR(T,aux),rs,PTR(T,offsets),cs,inner);}
COMPLEX_DOTPAIR(BLASComplex<float>,c64)
COMPLEX_DOTPAIR(BLASComplex<double>,c128)
#undef COMPLEX_DOTPAIR
