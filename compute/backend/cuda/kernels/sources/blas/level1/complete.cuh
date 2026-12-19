#pragma once

// A reference implementation using typed complex storage and double
// coefficients. Reductions write only one scalar; async results stay resident.
template<class T> struct L1Magnitude {
    __device__ static double asum(T x){return fabs(double(x));}
    __device__ static double mag(T x){return fabs(double(x));}
    __device__ static double componentMax(T x){return mag(x);}
    __device__ static double scaledSquares(T x,double scale){double a=double(x)/scale;return a*a;}
};
template<class R> struct L1Magnitude<BLASComplex<R>> {
    __device__ static double asum(BLASComplex<R> x){return fabs(double(x.re))+fabs(double(x.im));}
    __device__ static double mag(BLASComplex<R> x){return (isnan(x.re)||isnan(x.im))?nan(""):hypot(double(x.re),double(x.im));}
    // Normalize individual components before squaring. Computing a
    // rounded per-element hypot first loses subnormal information.
    __device__ static double componentMax(BLASComplex<R> x){
        return (isnan(x.re)||isnan(x.im))?nan(""):fmax(fabs(double(x.re)),fabs(double(x.im)));
    }
    __device__ static double scaledSquares(BLASComplex<R> x,double scale){
        double r=double(x.re)/scale,i=double(x.im)/scale;return r*r+i*i;
    }
};
template<class T> __device__ void l1Rotate(BLAS_PARAMS){
    T a=BLASTraits<T>::coefficient(alpha,0),b=BLASTraits<T>::coefficient(beta,__longlong_as_double((I)aux));
    T c=BLASTraits<T>::coefficient(__longlong_as_double((I)offsets),__longlong_as_double((I)aux));
    T d=BLASTraits<T>::coefficient(__longlong_as_double((I)indices),0);
    T* u=PTR(T,x);T* v=PTR(T,y);
    LOOP{T p=u[i*xs],q=v[i*ys];u[i*xs]=a*p+b*q;v[i*ys]=c*p+d*q;}
}
template<class T,int Mode> __device__ void l1Update(BLAS_PARAMS){
    T* dst=PTR(T,y);T* src=PTR(T,x);
    T a=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    LOOP{
        if(Mode==0)dst[i*ys]=dst[i*ys]+a*src[i*xs];
        else if(Mode==1)dst[i*ys]=a*dst[i*ys];
        else if(Mode==2)dst[i*ys]=src[i*xs];
        else {T t=dst[i*ys];dst[i*ys]=src[i*xs];src[i*xs]=t;}
    }
}
template<class T> __device__ void l1Dot(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    const T* a=PTR(T,x);const T* b=PTR(T,aux);T result{};
    for(I i=0;i<inner;i++){T v=a[i*xs];if(flags&1)v=BLASTraits<T>::conj(v);result=result+v*b[i*cs];}
    *PTR(T,y)=result;
}
template<class T,int Kind> __device__ void l1Norm(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    const T* a=PTR(T,x);double scale=0,sum=0;
    for(I i=0;i<inner;i++){
        double v=Kind==0?L1Magnitude<T>::asum(a[i*xs]):Kind==2?L1Magnitude<T>::componentMax(a[i*xs]):L1Magnitude<T>::mag(a[i*xs]);
        if(isnan(v)){*PTR(double,y)=v;return;}
        if(Kind==0||Kind==1)sum+=v;
        else if(v>scale)scale=v;
    }
    if(Kind==2){
        if(scale!=0&&!isinf(scale)){
            for(I i=0;i<inner;i++)sum+=L1Magnitude<T>::scaledSquares(a[i*xs],scale);
            scale*=sqrt(sum);
        }
        *PTR(double,y)=scale;
    }else if(Kind==3)*PTR(double,y)=scale;
    else *PTR(double,y)=sum;
}
template<class T> __device__ void l1IAMAX(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    const T* a=PTR(T,x);I best=0;double v=-1;
    for(I i=0;i<inner;i++){
        double z=L1Magnitude<T>::asum(a[i*xs]);
        if(isnan(z)){best=i;break;}
        if(z>v){v=z;best=i;}
    }
    *PTR(I,y)=best;
}
extern "C" __global__ void l1_dsdot_f32(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    const float* a=PTR(float,x);const float* b=PTR(float,aux);double sum=0;
    for(I i=0;i<inner;i++)sum+=double(a[i*xs])*double(b[i*cs]);
    *PTR(double,y)=sum;
}
extern "C" __global__ void l1_sdsdot_f32(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    const float* a=PTR(float,x);const float* b=PTR(float,aux);double sum=0;
    for(I i=0;i<inner;i++)sum+=double(a[i*xs])*double(b[i*cs]);
    *PTR(float,y)=float(sum+alpha);
}
template<class T> __device__ void l1ScaleReal(BLAS_PARAMS){
    T a=BLASTraits<T>::coefficient(alpha,0);T* v=PTR(T,y);
    LOOP{v[i*ys]=BLASTraits<T>::scaleReal(v[i*ys],a);}
}
#define L1_ENTRIES(T,S) \
extern "C" __global__ void l1_rotate_##S(BLAS_PARAMS){l1Rotate<T>(BLAS_ARGS);} \
extern "C" __global__ void l1_asum_##S(BLAS_PARAMS){l1Norm<T,0>(BLAS_ARGS);} \
extern "C" __global__ void l1_iamax_##S(BLAS_PARAMS){l1IAMAX<T>(BLAS_ARGS);}
L1_ENTRIES(float,f32)
L1_ENTRIES(double,f64)
L1_ENTRIES(BLASComplex<float>,c64)
L1_ENTRIES(BLASComplex<double>,c128)
#undef L1_ENTRIES
#define L1_COMPLEX(T,S) \
extern "C" __global__ void l1_scale_real_##S(BLAS_PARAMS){l1ScaleReal<T>(BLAS_ARGS);} \
extern "C" __global__ void l1_axpy_##S(BLAS_PARAMS){l1Update<T,0>(BLAS_ARGS);} \
extern "C" __global__ void l1_scale_##S(BLAS_PARAMS){l1Update<T,1>(BLAS_ARGS);} \
extern "C" __global__ void l1_copy_##S(BLAS_PARAMS){l1Update<T,2>(BLAS_ARGS);} \
extern "C" __global__ void l1_swap_##S(BLAS_PARAMS){l1Update<T,3>(BLAS_ARGS);} \
extern "C" __global__ void l1_dot_##S(BLAS_PARAMS){l1Dot<T>(BLAS_ARGS);} \
extern "C" __global__ void l1_norm1_##S(BLAS_PARAMS){l1Norm<T,1>(BLAS_ARGS);} \
extern "C" __global__ void l1_norm2_##S(BLAS_PARAMS){l1Norm<T,2>(BLAS_ARGS);} \
extern "C" __global__ void l1_norminf_##S(BLAS_PARAMS){l1Norm<T,3>(BLAS_ARGS);}
L1_COMPLEX(BLASComplex<float>,c64)
L1_COMPLEX(BLASComplex<double>,c128)
#undef L1_COMPLEX

