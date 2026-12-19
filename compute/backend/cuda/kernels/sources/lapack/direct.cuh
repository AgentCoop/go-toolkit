#pragma once

// Unblocked, stride-aware correctness kernels. Direct solvers use one
// dependency-ordered worker and never copy matrix operands to host memory.
template<class T> __device__ int lapLU(LapMatrix<T> a,LapVector<I> piv){
    bool singular=false;
    for(I k=0;k<lapMin(a.m,a.n);k++){
        I p=k;double best=-1;
        for(I i=k;i<a.m;i++){
            T v=a.at(i,k);if(!lapFinite(v))return LapNonFinite;
            double m=lapAbs1(v);if(m>best){best=m;p=i;}
        }
        piv.set(k,p);
        if(p!=k)for(I j=0;j<a.n;j++){T v=a.at(k,j);a.set(k,j,a.at(p,j));a.set(p,j,v);}
        T d=a.at(k,k);
        if(d==T()){singular=true;continue;}
        for(I i=k+1;i<a.m;i++){
            T l=a.at(i,k)/d;a.set(i,k,l);
            for(I j=k+1;j<a.n;j++)a.set(i,j,a.at(i,j)-l*a.at(k,j));
        }
    }
    return singular?LapSingular:LapOK;
}
template<class T> __device__ int lapCheckLU(LapMatrix<T> a,LapVector<I> piv){
    for(I i=0;i<a.m;i++){
        I p=piv.at(i);if(p<i||p>=a.m)return LapBadPivot;
        T d=a.at(i,i);if(d==T())return LapSingular;if(!lapFinite(d))return LapNonFinite;
    }
    return LapOK;
}
template<class T> __device__ T lapOpAt(LapMatrix<T> a,I i,I j,U trans){
    T v=trans?a.at(j,i):a.at(i,j);
    return trans==2?BLASTraits<T>::conj(v):v;
}
template<class T> __device__ int lapSolveLU(LapMatrix<T> a,LapMatrix<T> b,LapVector<I> piv,U trans){
    I n=a.m;
    for(I c=0;c<b.n;c++){
        if(!trans){
            for(I i=0;i<n;i++){I p=piv.at(i);if(p!=i){T v=b.at(i,c);b.set(i,c,b.at(p,c));b.set(p,c,v);}}
            for(I i=0;i<n;i++){T v=b.at(i,c);for(I j=0;j<i;j++)v=v-a.at(i,j)*b.at(j,c);b.set(i,c,v);}
            for(I i=n;i-->0;){T v=b.at(i,c);for(I j=i+1;j<n;j++)v=v-a.at(i,j)*b.at(j,c);b.set(i,c,v/a.at(i,i));}
        }else{
            for(I i=0;i<n;i++){T v=b.at(i,c);for(I j=0;j<i;j++)v=v-lapOpAt(a,i,j,trans)*b.at(j,c);b.set(i,c,v/lapOpAt(a,i,i,trans));}
            for(I i=n;i-->0;){T v=b.at(i,c);for(I j=i+1;j<n;j++)v=v-lapOpAt(a,i,j,trans)*b.at(j,c);b.set(i,c,v);}
            for(I i=n;i-->0;){I p=piv.at(i);if(p!=i){T v=b.at(i,c);b.set(i,c,b.at(p,c));b.set(p,c,v);}}
        }
    }
    return LapOK;
}
template<class T,int Mode> __device__ void lapLUEntry(BLAS_PARAMS){
    LAP_SERIAL;
    auto a=LAP_MATRIX_A(T),b=LAP_MATRIX_B(T);auto piv=LAP_VECTOR(I);
    int status=LapOK;
    if(Mode==0||Mode==2)status=lapLU(a,piv);
    if(status==LapOK&&Mode!=0){
        status=lapCheckLU(a,piv);
        if(status==LapOK){if(Mode==3)b.identity();status=lapSolveLU(a,b,piv,flags);}
    }
    *PTR(int,aux)=status;
}
template<class T> __device__ T lapCholAt(LapMatrix<T> a,I i,I j,bool upper){
    return upper?BLASTraits<T>::conj(a.at(j,i)):a.at(i,j);
}
template<class T> __device__ void lapCholSet(LapMatrix<T> a,I i,I j,bool upper,T v){
    if(upper)a.set(j,i,BLASTraits<T>::conj(v));else a.set(i,j,v);
}
template<class T> __device__ int lapCholesky(LapMatrix<T> a,bool upper){
    for(I j=0;j<a.m;j++){
        double d=LapScalar<T>::re(a.at(j,j));
        for(I k=0;k<j;k++){T z=lapCholAt(a,j,k,upper);double r=LapScalar<T>::re(z),v=LapScalar<T>::im(z);d-=r*r+v*v;}
        if(!(d>0)||isinf(d))return LapNotPD;
        T dj=LapScalar<T>::make(sqrt(d),0);lapCholSet(a,j,j,upper,dj);
        for(I i=j+1;i<a.m;i++){
            T v=lapCholAt(a,i,j,upper);
            for(I k=0;k<j;k++)v=v-lapCholAt(a,i,k,upper)*BLASTraits<T>::conj(lapCholAt(a,j,k,upper));
            lapCholSet(a,i,j,upper,v/dj);
        }
    }
    return LapOK;
}
template<class T> __device__ int lapCheckChol(LapMatrix<T> a){
    for(I i=0;i<a.m;i++){
        T v=a.at(i,i);double d=LapScalar<T>::re(v);
        if(!(d>0)||isinf(d)||LapScalar<T>::im(v)!=0)return LapNotPD;
    }
    return LapOK;
}
template<class T> __device__ int lapSolveChol(LapMatrix<T> a,LapMatrix<T> b,bool upper){
    I n=a.m;
    for(I c=0;c<b.n;c++){
        for(I i=0;i<n;i++){T v=b.at(i,c);for(I j=0;j<i;j++)v=v-lapCholAt(a,i,j,upper)*b.at(j,c);b.set(i,c,v/lapCholAt(a,i,i,upper));}
        for(I i=n;i-->0;){T v=b.at(i,c);for(I j=i+1;j<n;j++)v=v-BLASTraits<T>::conj(lapCholAt(a,j,i,upper))*b.at(j,c);b.set(i,c,v/BLASTraits<T>::conj(lapCholAt(a,i,i,upper)));}
    }
    return LapOK;
}
template<class T,int Mode> __device__ void lapCholEntry(BLAS_PARAMS){
    LAP_SERIAL;
    auto a=LAP_MATRIX_A(T),b=LAP_MATRIX_B(T);
    int status=LapOK;bool upper=(flags&1)!=0;
    if(Mode==0||Mode==2)status=lapCholesky(a,upper);
    if(status==LapOK&&Mode!=0){
        status=lapCheckChol(a);if(status==LapOK){if(Mode==3)b.identity();status=lapSolveChol(a,b,upper);}
    }
    *PTR(int,aux)=status;
}
template<class T> __device__ void lapTriInverse(BLAS_PARAMS){
    LAP_SERIAL;auto a=LAP_MATRIX_A(T),b=LAP_MATRIX_B(T);
    bool upper=flags&1,unit=flags&2;U trans=(flags>>2)&3;
    if(trans)upper=!upper;
    *PTR(int,aux)=LapOK;
    if(!unit)for(I i=0;i<a.m;i++){
        T d=a.at(i,i);if(d==T()){*PTR(int,aux)=LapSingular;return;}
        if(!lapFinite(d)){*PTR(int,aux)=LapNonFinite;return;}
    }
    b.identity();
    for(I c=0;c<a.n;c++)for(I k=0;k<a.m;k++){
        I i=upper?a.m-1-k:k,lo=upper?i+1:0,hi=upper?a.m:i;
        T v=b.at(i,c);for(I j=lo;j<hi;j++)v=v-lapOpAt(a,i,j,trans)*b.at(j,c);
        if(!unit)v=v/lapOpAt(a,i,i,trans);
        b.set(i,c,v);
    }
}
#define LAP_DIRECT(T,S) \
extern "C" __global__ void lap_getrf_##S(BLAS_PARAMS){lapLUEntry<T,0>(BLAS_ARGS);} \
extern "C" __global__ void lap_getrs_##S(BLAS_PARAMS){lapLUEntry<T,1>(BLAS_ARGS);} \
extern "C" __global__ void lap_gesv_##S(BLAS_PARAMS){lapLUEntry<T,2>(BLAS_ARGS);} \
extern "C" __global__ void lap_getri_##S(BLAS_PARAMS){lapLUEntry<T,3>(BLAS_ARGS);} \
extern "C" __global__ void lap_potrf_##S(BLAS_PARAMS){lapCholEntry<T,0>(BLAS_ARGS);} \
extern "C" __global__ void lap_potrs_##S(BLAS_PARAMS){lapCholEntry<T,1>(BLAS_ARGS);} \
extern "C" __global__ void lap_posv_##S(BLAS_PARAMS){lapCholEntry<T,2>(BLAS_ARGS);} \
extern "C" __global__ void lap_potri_##S(BLAS_PARAMS){lapCholEntry<T,3>(BLAS_ARGS);} \
extern "C" __global__ void lap_trtri_##S(BLAS_PARAMS){lapTriInverse<T>(BLAS_ARGS);}
LAP_DIRECT(float,f32)
LAP_DIRECT(double,f64)
LAP_DIRECT(BLASComplex<float>,c64)
LAP_DIRECT(BLASComplex<double>,c128)
#undef LAP_DIRECT
