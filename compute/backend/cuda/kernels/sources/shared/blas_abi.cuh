#pragma once

// BLAS reference kernels use the common launch ABI plus a final flags
// word. The real parts of coefficients are always passed as double; offsets
// and indices carry the bit patterns of their imaginary components.
// Complex storage matches Go's adjacent real/imaginary component layout.
template<class R> struct BLASComplex {
    R re, im;
    __device__ BLASComplex(R a=0,R b=0):re(a),im(b){}
    __device__ BLASComplex operator+(BLASComplex b)const{return {re+b.re,im+b.im};}
    __device__ BLASComplex operator-(BLASComplex b)const{return {re-b.re,im-b.im};}
    __device__ BLASComplex operator*(BLASComplex b)const{return {re*b.re-im*b.im,re*b.im+im*b.re};}
    __device__ BLASComplex operator/(BLASComplex b)const{
        // Ratio form avoids squaring the diagonal.
        if(fabs(b.re)>=fabs(b.im)){
            R r=b.im/b.re,den=b.re+b.im*r;
            return {(re+im*r)/den,(im-re*r)/den};
        }
        R r=b.re/b.im,den=b.im+b.re*r;
        return {(re*r+im)/den,(im*r-re)/den};
    }
    __device__ bool operator==(BLASComplex b)const{return re==b.re&&im==b.im;}
};
static_assert(sizeof(BLASComplex<float>)==2*sizeof(float),"complex64 storage");
static_assert(sizeof(BLASComplex<double>)==2*sizeof(double),"complex128 storage");

template<class T> struct BLASTraits{
    __device__ static T coefficient(double r,double){return T(r);}
    __device__ static T conj(T v){return v;}
    __device__ static T real(T v){return v;}
    __device__ static T scaleReal(T a,T b){return a*b;}
};
template<class R> struct BLASTraits<BLASComplex<R>>{
    using T=BLASComplex<R>;
    __device__ static T coefficient(double r,double i){return T(R(r),R(i));}
    __device__ static T conj(T v){return T(v.re,-v.im);}
    __device__ static T real(T v){return T(v.re,0);}
    __device__ static T scaleReal(T a,T b){return T(a.re*b.re,a.im*b.re);}
};


#define BLAS_PARAMS PARAMS(double),U flags
#define BLAS_ARGS n,y,ys,x,xs,alpha,beta,aux,cols,rs,cs,inner,br,bc,offsets,indices,flags

template<class T> __device__ double numericReal(T v){return double(v);}
template<class T> __device__ double numericImag(T){return 0;}
template<class R> __device__ double numericReal(BLASComplex<R> v){return double(v.re);}
template<class R> __device__ double numericImag(BLASComplex<R> v){return double(v.im);}
