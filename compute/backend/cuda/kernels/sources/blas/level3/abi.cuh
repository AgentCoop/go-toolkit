#pragma once

// Level 3 reference kernels use the common launch ABI plus a final flags
// word. The real parts of coefficients are always passed as double; offsets
// and indices carry the bit patterns of their imaginary components.
// Complex storage matches Go's adjacent real/imaginary component layout.
template<class R> struct L3Complex {
    R re, im;
    __device__ L3Complex(R a=0,R b=0):re(a),im(b){}
    __device__ L3Complex operator+(L3Complex b)const{return {re+b.re,im+b.im};}
    __device__ L3Complex operator-(L3Complex b)const{return {re-b.re,im-b.im};}
    __device__ L3Complex operator*(L3Complex b)const{return {re*b.re-im*b.im,re*b.im+im*b.re};}
    __device__ L3Complex operator/(L3Complex b)const{
        // Ratio form avoids squaring the diagonal.
        if(fabs(b.re)>=fabs(b.im)){
            R r=b.im/b.re,den=b.re+b.im*r;
            return {(re+im*r)/den,(im-re*r)/den};
        }
        R r=b.re/b.im,den=b.im+b.re*r;
        return {(re*r+im)/den,(im*r-re)/den};
    }
    __device__ bool operator==(L3Complex b)const{return re==b.re&&im==b.im;}
};
static_assert(sizeof(L3Complex<float>)==2*sizeof(float),"complex64 storage");
static_assert(sizeof(L3Complex<double>)==2*sizeof(double),"complex128 storage");

template<class T> struct L3Traits{
    __device__ static T coefficient(double r,double){return T(r);}
    __device__ static T conj(T v){return v;}
    __device__ static T real(T v){return v;}
    __device__ static T scaleReal(T a,T b){return a*b;}
};
template<class R> struct L3Traits<L3Complex<R>>{
    using T=L3Complex<R>;
    __device__ static T coefficient(double r,double i){return T(R(r),R(i));}
    __device__ static T conj(T v){return T(v.re,-v.im);}
    __device__ static T real(T v){return T(v.re,0);}
    __device__ static T scaleReal(T a,T b){return T(a.re*b.re,a.im*b.re);}
};

enum : U { L3Upper=1,L3Right=2,L3Unit=4,L3ConjA=8,L3ConjB=16 };
#define L3_PARAMS PARAMS(double),U flags
template<class T> __device__ T l3At(const T* p,I i,I j,I r,I c,bool conj){
    T v=p[i*r+j*c];return conj?L3Traits<T>::conj(v):v;
}

#define L3_ARGS n,y,ys,x,xs,alpha,beta,aux,cols,rs,cs,inner,br,bc,offsets,indices,flags
