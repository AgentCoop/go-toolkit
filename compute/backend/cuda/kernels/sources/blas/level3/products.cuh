#pragma once

template<class T,bool Herm> __device__ T l3Structured(const T* a,I i,I j,I r,I c,U flags){
    if(Herm&&i==j)return BLASTraits<T>::real(a[i*r+j*c]);
    if((flags&L3Upper)?i>j:j>i)return l3At(a,j,i,r,c,Herm);
    return a[i*r+j*c];
}
template<class T,bool Structured,bool Herm>
__device__ void l3Product(BLAS_PARAMS){
    T* dst=PTR(T,y);const T* a=PTR(T,x);const T* b=PTR(T,aux);
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    T be=BLASTraits<T>::coefficient(beta,__longlong_as_double((I)indices));
    LOOP{
        I row=i/cols,col=i%cols;
        T value{};
        if(!(al==T{})&&inner){
            T sum{};
            for(I k=0;k<inner;k++){
                if(!Structured)sum=sum+l3At(a,row,k,xs,rs,flags&L3ConjA)*l3At(b,k,col,br,bc,flags&L3ConjB);
                else if(flags&L3Right)sum=sum+b[row*br+k*bc]*l3Structured<T,Herm>(a,k,col,xs,rs,flags);
                else sum=sum+l3Structured<T,Herm>(a,row,k,xs,rs,flags)*b[k*br+col*bc];
            }
            value=al*sum;
        }
        if(!(be==T{}))value=value+be*dst[row*ys+col*cs];
        dst[row*ys+col*cs]=value;
    }
}
template<class T,bool Two,bool Herm>
__device__ void l3Rank(BLAS_PARAMS){
    T* dst=PTR(T,y);const T* a=PTR(T,x);const T* b=PTR(T,aux);
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    T be=BLASTraits<T>::coefficient(beta,__longlong_as_double((I)indices));
    LOOP{
        I row=i/cols,col=i%cols;
        if((flags&L3Upper)?row>col:col>row)continue;
        T value{};
        if(!(al==T{})&&inner){
            T first{},second{};
            for(I k=0;k<inner;k++){
                T ai=l3At(a,row,k,xs,rs,flags&L3ConjA);
                T bj=l3At(b,col,k,br,bc,flags&L3ConjB);
                if(Herm)bj=BLASTraits<T>::conj(bj);
                first=first+ai*bj;
                if(Two){
                    T bi=l3At(b,row,k,br,bc,flags&L3ConjB);
                    T aj=l3At(a,col,k,xs,rs,flags&L3ConjA);
                    if(Herm)aj=BLASTraits<T>::conj(aj);
                    second=second+bi*aj;
                }
            }
            value=Herm&&!Two?BLASTraits<T>::scaleReal(first,al):al*first;
            if(Two)value=value+(Herm?BLASTraits<T>::conj(al):al)*second;
        }
        if(!(be==T{})){
            T old=dst[row*ys+col*cs];
            if(Herm&&row==col)old=BLASTraits<T>::real(old);
            value=value+(Herm?BLASTraits<T>::scaleReal(old,be):be*old);
        }
        if(Herm&&row==col)value=BLASTraits<T>::real(value);
        dst[row*ys+col*cs]=value;
    }
}

#define L3_LINEAR_ENTRIES(T,S) \
extern "C" __global__ void l3_gemm_##S(BLAS_PARAMS){l3Product<T,false,false>(BLAS_ARGS);} \
extern "C" __global__ void l3_symm_##S(BLAS_PARAMS){l3Product<T,true,false>(BLAS_ARGS);} \
extern "C" __global__ void l3_hemm_##S(BLAS_PARAMS){l3Product<T,true,true>(BLAS_ARGS);} \
extern "C" __global__ void l3_syrk_##S(BLAS_PARAMS){l3Rank<T,false,false>(BLAS_ARGS);} \
extern "C" __global__ void l3_syr2k_##S(BLAS_PARAMS){l3Rank<T,true,false>(BLAS_ARGS);} \
extern "C" __global__ void l3_herk_##S(BLAS_PARAMS){l3Rank<T,false,true>(BLAS_ARGS);} \
extern "C" __global__ void l3_her2k_##S(BLAS_PARAMS){l3Rank<T,true,true>(BLAS_ARGS);} \
extern "C" __global__ void l3_trmm_##S(BLAS_PARAMS){l3Triangular<T,false>(BLAS_ARGS);}
