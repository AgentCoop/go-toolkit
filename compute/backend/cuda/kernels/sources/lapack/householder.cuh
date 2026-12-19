#pragma once

// QR and LQ share one virtual QR access pattern. LQ operates on A^H
// without transposition or extra buffers.
template<class T> struct LapReflectors{
    LapMatrix<T> a;bool lq;
    __device__ I rows()const{return lq?a.n:a.m;}
    __device__ I cols()const{return lq?a.m:a.n;}
    __device__ T at(I i,I j)const{return lq?BLASTraits<T>::conj(a.at(j,i)):a.at(i,j);}
    __device__ void set(I i,I j,T v)const{if(lq)a.set(j,i,BLASTraits<T>::conj(v));else a.set(i,j,v);}
    __device__ T v(I i,I k,bool conjV)const{T z=at(i,k);return conjV?BLASTraits<T>::conj(z):z;}
    __device__ int factor(LapVector<T> tau,LapVector<I> piv={nullptr,0,0})const{
        if(piv.p)for(I j=0;j<cols();j++)piv.set(j,j);
        for(I k=0;k<lapMin(rows(),cols());k++){
            if(piv.p){
                I p=k;double best=-1;
                for(I j=k;j<cols();j++){
                    double norm=0;
                    for(I i=k;i<rows();i++){
                        T z=at(i,j);if(!lapFinite(z))return LapNonFinite;
                        norm=hypot(norm,LapScalar<T>::re(z));norm=hypot(norm,LapScalar<T>::im(z));
                    }
                    if(norm>best){best=norm;p=j;}
                }
                if(p!=k){
                    for(I i=0;i<rows();i++){T z=at(i,k);set(i,k,at(i,p));set(i,p,z);}
                    I old=piv.at(k);piv.set(k,piv.at(p));piv.set(p,old);
                }
            }
            T alpha=at(k,k);double ar=LapScalar<T>::re(alpha),ai=LapScalar<T>::im(alpha);
            if(!lapFinite(alpha))return LapNonFinite;
            double scale=fmax(fabs(ar),fabs(ai));bool tail=false;
            for(I i=k+1;i<rows();i++){
                T z=at(i,k);if(!lapFinite(z))return LapNonFinite;
                scale=fmax(scale,fmax(fabs(LapScalar<T>::re(z)),fabs(LapScalar<T>::im(z))));
                tail=tail||!(z==T());
            }
            if(!tail&&ai==0){tau.set(k,T());continue;}
            ar/=scale;ai/=scale;
            double ss=ar*ar+ai*ai;
            for(I i=k+1;i<rows();i++){T z=at(i,k);double r=LapScalar<T>::re(z)/scale,v=LapScalar<T>::im(z)/scale;ss+=r*r+v*v;}
            double bs=-copysign(sqrt(ss),ar),beta=scale*bs;
            T t=LapScalar<T>::make(1-ar/bs,-ai/bs),d=LapScalar<T>::make(beta,0);
            if(!lapFinite(d)||d==T())return LapNonFinite;
            double dr=ar-bs,di=ai,den=dr*dr+di*di;
            for(I i=k+1;i<rows();i++){
                T z=at(i,k);double r=LapScalar<T>::re(z)/scale,v=LapScalar<T>::im(z)/scale;
                set(i,k,LapScalar<T>::make((r*dr+v*di)/den,(v*dr-r*di)/den));
            }
            tau.set(k,t);set(k,k,d);T tc=BLASTraits<T>::conj(t);
            for(I j=k+1;j<cols();j++){
                T v=at(k,j);for(I i=k+1;i<rows();i++)v=v+BLASTraits<T>::conj(at(i,k))*at(i,j);
                v=v*tc;set(k,j,at(k,j)-v);
                for(I i=k+1;i<rows();i++)set(i,j,at(i,j)-at(i,k)*v);
            }
        }
        return LapOK;
    }
    __device__ void apply(LapMatrix<T> b,LapVector<T> tau,bool right,U trans)const{
        bool reverse,conjT,conjV=trans==1;
        if(!lq){reverse=trans!=0;conjT=trans==2;}
        else{reverse=trans==0;conjT=trans!=2;}
        if(!right)reverse=!reverse;
        for(I step=0;step<tau.n;step++){
            I k=reverse?tau.n-1-step:step;T t=tau.at(k);
            if(conjT)t=BLASTraits<T>::conj(t);
            if(t==T())continue;
            if(!right){
                for(I j=0;j<b.n;j++){
                    T sum=b.at(k,j);for(I i=k+1;i<rows();i++)sum=sum+BLASTraits<T>::conj(v(i,k,conjV))*b.at(i,j);
                    sum=sum*t;b.set(k,j,b.at(k,j)-sum);
                    for(I i=k+1;i<rows();i++)b.set(i,j,b.at(i,j)-v(i,k,conjV)*sum);
                }
            }else{
                for(I i=0;i<b.m;i++){
                    T sum=b.at(i,k);for(I j=k+1;j<rows();j++)sum=sum+b.at(i,j)*v(j,k,conjV);
                    sum=sum*t;b.set(i,k,b.at(i,k)-sum);
                    for(I j=k+1;j<rows();j++)b.set(i,j,b.at(i,j)-sum*BLASTraits<T>::conj(v(j,k,conjV)));
                }
            }
        }
    }
};
template<class T> __device__ int lapGels(LapMatrix<T> a,LapMatrix<T> b,LapVector<T> tau){
    LapReflectors<T> q{a,a.m<a.n};
    int status=q.factor(tau);if(status!=LapOK)return status;
    for(I i=0;i<lapMin(a.m,a.n);i++){
        T d=a.at(i,i);if(d==T())return LapRank;if(!lapFinite(d))return LapNonFinite;
    }
    if(a.m>=a.n){
        q.apply(b,tau,false,2);
        for(I c=0;c<b.n;c++)for(I i=a.n;i-->0;){
            T v=b.at(i,c);for(I j=i+1;j<a.n;j++)v=v-a.at(i,j)*b.at(j,c);
            b.set(i,c,v/a.at(i,i));
        }
    }else{
        for(I c=0;c<b.n;c++){
            for(I i=0;i<a.m;i++){T v=b.at(i,c);for(I j=0;j<i;j++)v=v-a.at(i,j)*b.at(j,c);b.set(i,c,v/a.at(i,i));}
            for(I i=a.m;i<a.n;i++)b.set(i,c,T());
        }
        q.apply(b,tau,false,2);
    }
    return LapOK;
}
template<class T,bool LQ,int Mode> __device__ void lapQEntry(BLAS_PARAMS){
    LAP_SERIAL;auto a=LAP_MATRIX_A(T),b=LAP_MATRIX_B(T);auto tau=LAP_VECTOR(T);
    LapReflectors<T> q{a,LQ};
    int status=LapOK;
    if(Mode==0)status=q.factor(tau);
    else if(Mode==1){b.identity();q.apply(b,tau,LQ,0);}
    else if(Mode==2)q.apply(b,tau,(flags&1)!=0,(flags>>2)&3);
    else status=lapGels(a,b,tau);
    if(Mode==0||Mode==3)*PTR(int,aux)=status;
}
template<class T> __device__ void lapPivotedQR(BLAS_PARAMS){
    LAP_SERIAL;auto a=LAP_MATRIX_A(T);
    auto tau=LapVector<T>{PTR(T,offsets),br,lapMin(inner,cols)};
    auto piv=LapVector<I>{PTR(I,indices),bc,cols};
    LapReflectors<T> q{a,false};*PTR(int,aux)=q.factor(tau,piv);
}
#define LAP_Q(T,S) \
extern "C" __global__ void lap_geqp3_##S(BLAS_PARAMS){lapPivotedQR<T>(BLAS_ARGS);} \
extern "C" __global__ void lap_geqrf_##S(BLAS_PARAMS){lapQEntry<T,false,0>(BLAS_ARGS);} \
extern "C" __global__ void lap_gelqf_##S(BLAS_PARAMS){lapQEntry<T,true,0>(BLAS_ARGS);} \
extern "C" __global__ void lap_orgqr_##S(BLAS_PARAMS){lapQEntry<T,false,1>(BLAS_ARGS);} \
extern "C" __global__ void lap_orglq_##S(BLAS_PARAMS){lapQEntry<T,true,1>(BLAS_ARGS);} \
extern "C" __global__ void lap_ormqr_##S(BLAS_PARAMS){lapQEntry<T,false,2>(BLAS_ARGS);} \
extern "C" __global__ void lap_ormlq_##S(BLAS_PARAMS){lapQEntry<T,true,2>(BLAS_ARGS);} \
extern "C" __global__ void lap_gels_##S(BLAS_PARAMS){lapQEntry<T,false,3>(BLAS_ARGS);}
LAP_Q(float,f32)
LAP_Q(double,f64)
LAP_Q(BLASComplex<float>,c64)
LAP_Q(BLASComplex<double>,c128)
#undef LAP_Q
