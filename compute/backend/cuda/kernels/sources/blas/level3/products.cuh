#pragma once

template<class T,bool Herm> __device__ T l3Structured(const T* a,I i,I j,I r,I c,U flags){
    if(Herm&&i==j)return L3Traits<T>::real(a[i*r+j*c]);
    if((flags&L3Upper)?i>j:j>i)return l3At(a,j,i,r,c,Herm);
    return a[i*r+j*c];
}
template<class T,bool Structured,bool Herm>
__device__ void l3Product(L3_PARAMS){
    T* dst=PTR(T,y);const T* a=PTR(T,x);const T* b=PTR(T,aux);
    T al=L3Traits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    T be=L3Traits<T>::coefficient(beta,__longlong_as_double((I)indices));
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
__device__ void l3Rank(L3_PARAMS){
    T* dst=PTR(T,y);const T* a=PTR(T,x);const T* b=PTR(T,aux);
    T al=L3Traits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    T be=L3Traits<T>::coefficient(beta,__longlong_as_double((I)indices));
    LOOP{
        I row=i/cols,col=i%cols;
        if((flags&L3Upper)?row>col:col>row)continue;
        T value{};
        if(!(al==T{})&&inner){
            T first{},second{};
            for(I k=0;k<inner;k++){
                T ai=l3At(a,row,k,xs,rs,flags&L3ConjA);
                T bj=l3At(b,col,k,br,bc,flags&L3ConjB);
                if(Herm)bj=L3Traits<T>::conj(bj);
                first=first+ai*bj;
                if(Two){
                    T bi=l3At(b,row,k,br,bc,flags&L3ConjB);
                    T aj=l3At(a,col,k,xs,rs,flags&L3ConjA);
                    if(Herm)aj=L3Traits<T>::conj(aj);
                    second=second+bi*aj;
                }
            }
            value=Herm&&!Two?L3Traits<T>::scaleReal(first,al):al*first;
            if(Two)value=value+(Herm?L3Traits<T>::conj(al):al)*second;
        }
        if(!(be==T{})){
            T old=dst[row*ys+col*cs];
            if(Herm&&row==col)old=L3Traits<T>::real(old);
            value=value+(Herm?L3Traits<T>::scaleReal(old,be):be*old);
        }
        if(Herm&&row==col)value=L3Traits<T>::real(value);
        dst[row*ys+col*cs]=value;
    }
}

#define L3_LINEAR_ENTRIES(T,S) \
extern "C" __global__ void l3_gemm_##S(L3_PARAMS){l3Product<T,false,false>(L3_ARGS);} \
extern "C" __global__ void l3_symm_##S(L3_PARAMS){l3Product<T,true,false>(L3_ARGS);} \
extern "C" __global__ void l3_hemm_##S(L3_PARAMS){l3Product<T,true,true>(L3_ARGS);} \
extern "C" __global__ void l3_syrk_##S(L3_PARAMS){l3Rank<T,false,false>(L3_ARGS);} \
extern "C" __global__ void l3_syr2k_##S(L3_PARAMS){l3Rank<T,true,false>(L3_ARGS);} \
extern "C" __global__ void l3_herk_##S(L3_PARAMS){l3Rank<T,false,true>(L3_ARGS);} \
extern "C" __global__ void l3_her2k_##S(L3_PARAMS){l3Rank<T,true,true>(L3_ARGS);} \
extern "C" __global__ void l3_trmm_##S(L3_PARAMS){l3Triangular<T,false>(L3_ARGS);}
