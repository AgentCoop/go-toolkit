#pragma once

template<class T,bool Solve>
__device__ void l3Triangular(BLAS_PARAMS){
    T* b=PTR(T,y);const T* a=PTR(T,x);
    T al=BLASTraits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    bool upper=flags&L3Upper,unit=flags&L3Unit,conj=flags&L3ConjA;
    if(Solve&&*PTR(const int,aux))return;
    I begin=(I)blockIdx.x*blockDim.x+threadIdx.x;
    I step=(I)gridDim.x*blockDim.x;
    for(I col=begin;col<cols;col+=step){
        for(I k=0;k<inner;k++){
            I row=Solve==upper?inner-1-k:k;
            I lo=upper?row+1:0,hi=upper?inner:row;
            T* dst=b+row*ys+col*cs;
            if(al==T{}){*dst=T{};continue;}
            T sum=*dst;
            if(Solve){
                sum=al*sum;
                for(I j=lo;j<hi;j++)sum=sum-l3At(a,row,j,xs,rs,conj)*b[j*ys+col*cs];
                if(!unit)sum=sum/l3At(a,row,row,xs,rs,conj);
            }else{
                if(!unit)sum=sum*l3At(a,row,row,xs,rs,conj);
                for(I j=lo;j<hi;j++)sum=sum+l3At(a,row,j,xs,rs,conj)*b[j*ys+col*cs];
                sum=al*sum;
            }
            *dst=sum;
        }
    }
}
