#pragma once

// LAPACK uses the extended BLAS ABI: input matrix x has (inner,cols)
// dimensions, output matrix y has (br,bc) dimensions, offsets is the
// resident pivot/tau address, indices its signed element stride, aux status.
enum : int { LapOK=0,LapSingular=1,LapBadPivot=2,LapNotPD=3,LapNonFinite=4,LapRank=5,LapNoConvergence=6 };
template<class T> struct LapScalar{
    __device__ static double re(T v){return double(v);}
    __device__ static double im(T){return 0;}
    __device__ static T make(double r,double){return T(r);}
};
template<class R> struct LapScalar<BLASComplex<R>>{
    using T=BLASComplex<R>;
    __device__ static double re(T v){return double(v.re);}
    __device__ static double im(T v){return double(v.im);}
    __device__ static T make(double r,double i){return T(R(r),R(i));}
};
template<class T> __device__ double lapAbs1(T v){return fabs(LapScalar<T>::re(v))+fabs(LapScalar<T>::im(v));}
template<class T> __device__ bool lapFinite(T v){return isfinite(LapScalar<T>::re(v))&&isfinite(LapScalar<T>::im(v));}
template<class T> struct LapMatrix{
    T* p;I m,n,r,c;
    __device__ T at(I i,I j)const{return p[i*r+j*c];}
    __device__ void set(I i,I j,T v)const{p[i*r+j*c]=v;}
    __device__ void identity()const{for(I i=0;i<m;i++)for(I j=0;j<n;j++)set(i,j,T(i==j?1:0));}
};
template<class T> struct LapVector{
    T* p;I stride,n;
    __device__ T at(I i)const{return p[i*stride];}
    __device__ void set(I i,T v)const{p[i*stride]=v;}
};
__device__ I lapMin(I a,I b){return a<b?a:b;}
#define LAP_MATRIX_A(T) LapMatrix<T>{PTR(T,x),inner,cols,xs,rs}
#define LAP_MATRIX_B(T) LapMatrix<T>{PTR(T,y),br,bc,ys,cs}
#define LAP_VECTOR(T) LapVector<T>{PTR(T,offsets),(I)indices,lapMin(inner,cols)}
#define LAP_SERIAL if(blockIdx.x||threadIdx.x)return
