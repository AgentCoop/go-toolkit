#pragma once

// Flags are defined by level2Flags in the Go binding. The physical band
// and packed layouts are the classical column-wise BLAS layouts.
enum : U { L2Upper=1,L2Unit=2,L2Trans=4,L2Conj=8,L2Rank2=256,L2ConjRank=512,L2Solve=1024 };
__device__ I l2Tri(I x){return x%2==0?(x/2)*(x+1):x*((x+1)/2);}
__device__ bool l2Index(I i,I j,I rows,I xs,I rs,I kl,I ku,U flags,I& pos){
    int kind=(flags>>4)&3, storage=(flags>>6)&3;
    bool upper=flags&L2Upper;
    if(kind!=0 && (upper?i>j:i<j))return false;
    if(storage==0){pos=i*xs+j*rs;return true;}
    if(storage==1){
        if(i-j>kl||j-i>ku)return false;
        pos=(ku+i-j)*xs+j*rs;return true;
    }
    pos=(upper?l2Tri(j)+i:l2Tri(rows)-l2Tri(rows-j)+i-j)*xs;
    return true;
}
template<class T> __device__ bool l2At(const T* a,I i,I j,I rows,I xs,I rs,I kl,I ku,U flags,T& out){
    if(flags&L2Trans){I tmp=i;i=j;j=tmp;}
    int kind=(flags>>4)&3;
    if(kind==3 && i==j && (flags&L2Unit)){out=T(1);return true;}
    bool mirror=false;
    if(kind==1||kind==2){
        if((flags&L2Upper)?i>j:i<j){I tmp=i;i=j;j=tmp;mirror=true;}
    }
    I pos;
    if(!l2Index(i,j,rows,xs,rs,kl,ku,flags,pos))return false;
    out=a[pos];
    if(kind==2){if(i==j)out=BLASTraits<T>::real(out);else if(mirror)out=BLASTraits<T>::conj(out);}
    if(flags&L2Conj)out=BLASTraits<T>::conj(out);
    return true;
}
template<class T> __device__ void l2MV(BLAS_PARAMS){
    T* dst=PTR(T,y);const T* a=PTR(T,x);const T* v=PTR(T,aux);
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    T be=BLASTraits<T>::coefficient(beta,__longlong_as_double((I)indices));
    I len=(flags&L2Trans)?inner:cols;
    LOOP {
        T sum{};
        if(!(al==T{})){
            I lo=0,hi=len;
            if(((flags>>6)&3)==1){
                I kl=br,ku=bc;
                if(((flags>>4)&3)!=0)kl=ku=br+bc;
                if(flags&L2Trans){I t=kl;kl=ku;ku=t;}
                lo=i>kl?i-kl:0;hi=i+ku+1<len?i+ku+1:len;
            }
            for(I j=lo;j<hi;j++){T w;if(l2At(a,i,j,inner,xs,rs,br,bc,flags,w))sum=sum+w*v[j*cs];}
        }
        T result{};
        if(!(al==T{})&&len)result=al*sum;
        if(!(be==T{}))result=result+be*dst[i*ys];
        dst[i*ys]=result;
    }
}
template<class T,bool Solve> __device__ void l2TriVec(BLAS_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    T* v=PTR(T,y);const T* a=PTR(T,x);
    bool unit=flags&L2Unit, upper=(bool)(flags&L2Upper) != (bool)(flags&L2Trans);
    if(Solve){
        *PTR(int,aux)=0;
        if(!unit)for(I i=0;i<inner;i++){
            T d;l2At(a,i,i,inner,xs,rs,br,bc,flags,d);
            if(d==T{}){*PTR(int,aux)=1;return;}
        }
    }
    for(I k=0;k<inner;k++){
        I i=Solve==upper?inner-1-k:k;
        I lo=upper?i+1:0,hi=upper?inner:i;
        if(((flags>>6)&3)==1){
            I b=br+bc;
            if(lo<i-b)lo=i-b;
            if(hi>i+b+1)hi=i+b+1;
        }
        T d;l2At(a,i,i,inner,xs,rs,br,bc,flags,d);
        T sum=v[i*ys];if(!Solve)sum=sum*d;
        for(I j=lo;j<hi;j++){
            T w;if(l2At(a,i,j,inner,xs,rs,br,bc,flags,w)){
                if(Solve)sum=sum-w*v[j*ys];else sum=sum+w*v[j*ys];
            }
        }
        if(Solve&&!unit)sum=sum/d;
        v[i*ys]=sum;
    }
}
template<class T> __device__ void l2Rank(BLAS_PARAMS){
    T* a=PTR(T,x);const T* vx=PTR(T,aux);const T* vy=PTR(T,y);
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    if(al==T{})return;
    int kind=(flags>>4)&3;
    LOOP {
        I j=i,lo=0,hi=inner;
        if(kind!=0){if(flags&L2Upper)hi=j+1;else lo=j;}
        for(I row=lo;row<hi;row++){
            I pos;if(!l2Index(row,j,inner,xs,rs,br,bc,flags,pos))continue;
            T yj=vy[j*ys];if(kind==2||(flags&L2ConjRank))yj=BLASTraits<T>::conj(yj);
            T delta=al*vx[row*cs]*yj;
            if(flags&L2Rank2){
                if(kind==2)delta=delta+BLASTraits<T>::conj(al)*vy[row*ys]*BLASTraits<T>::conj(vx[j*cs]);
                else delta=delta+al*vy[row*ys]*vx[j*cs];
            }
            T v=a[pos]+delta;
            if(kind==2&&row==j)v=BLASTraits<T>::real(v);
            a[pos]=v;
        }
    }
}
#define L2_ENTRIES(T,S) \
extern "C" __global__ void l2_matvec_##S(BLAS_PARAMS){l2MV<T>(BLAS_ARGS);} \
extern "C" __global__ void l2_trmv_##S(BLAS_PARAMS){l2TriVec<T,false>(BLAS_ARGS);} \
extern "C" __global__ void l2_trsv_##S(BLAS_PARAMS){l2TriVec<T,true>(BLAS_ARGS);} \
extern "C" __global__ void l2_rank_##S(BLAS_PARAMS){l2Rank<T>(BLAS_ARGS);}
L2_ENTRIES(float,f32)
L2_ENTRIES(double,f64)
L2_ENTRIES(BLASComplex<float>,c64)
L2_ENTRIES(BLASComplex<double>,c128)
#undef L2_ENTRIES

