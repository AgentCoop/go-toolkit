#pragma once

// Deterministic cyclic Jacobi reference solvers. Scalar rotations and
// diagnostics use FP64; matrix updates narrow to the selected storage type.
using LapWide=BLASComplex<double>;
template<class T> __device__ LapWide lapWide(T v){return LapWide(LapScalar<T>::re(v),LapScalar<T>::im(v));}
template<class T> __device__ T lapNarrow(LapWide v){return LapScalar<T>::make(v.re,v.im);}
__device__ LapWide lapConj(LapWide v){return LapWide(v.re,-v.im);}
__device__ LapWide lapScale(LapWide v,double s){return LapWide(v.re*s,v.im*s);}
__device__ LapWide lapDivide(LapWide v,double s){return LapWide(v.re/s,v.im/s);}
__device__ double lapMag(LapWide v){return hypot(v.re,v.im);}
__device__ double lapComponent(LapWide v){return isnan(v.re)||isnan(v.im)?nan(""):fmax(fabs(v.re),fabs(v.im));}
struct LapRotation{double c,s,t;LapWide phase;bool active;};
__device__ LapRotation lapRotation(double delta,double g,LapWide phase){
    if(g==0)return {1,0,0,phase,false};
    double t=copysign(2*g/(fabs(delta)+hypot(delta,2*g)),delta),c=1/hypot(1.,t);
    return {c,t*c,t,phase,true};
}
template<class T> __device__ void lapRotateColumns(LapReflectors<T> a,I p,I q,LapRotation h){
    for(I i=0;i<a.rows();i++){
        LapWide u=lapWide(a.at(i,p)),v=lapWide(a.at(i,q));
        a.set(i,p,lapNarrow<T>(lapScale(u,h.c)-lapScale(lapConj(h.phase)*v,h.s)));
        a.set(i,q,lapNarrow<T>(lapScale(h.phase*u,h.s)+lapScale(v,h.c)));
    }
}
template<class T> __device__ int lapEigen(LapMatrix<T> a,LapMatrix<T> z,LapVector<double> w,bool upper,double tol,I sweeps){
    I n=a.m;double scale=0;
    for(I i=0;i<n;i++)for(I j=0;j<=i;j++){
        LapWide v=lapWide(lapCholAt(a,i,j,upper));if(i==j)v.im=0;
        double q=lapComponent(v);if(!isfinite(q))return LapNonFinite;scale=fmax(scale,q);
    }
    if(scale==0)scale=1;
    for(I i=0;i<n;i++)for(I j=0;j<=i;j++){
        LapWide v=lapWide(lapCholAt(a,i,j,upper));if(i==j)v.im=0;
        v=lapDivide(v,scale);a.set(i,j,lapNarrow<T>(v));a.set(j,i,lapNarrow<T>(lapConj(v)));
    }
    z.identity();LapReflectors<T> vec{z,false};
    bool converged=n<2;
    for(I sweep=0;sweep<sweeps&&!converged;sweep++){
        converged=true;
        for(I p=0;p<n;p++)for(I q=p+1;q<n;q++){
            LapWide g=lapWide(a.at(p,q));double mag=lapMag(g);
            if(mag<=tol)continue;
            converged=false;
            double av=LapScalar<T>::re(a.at(p,p)),bv=LapScalar<T>::re(a.at(q,q));
            auto h=lapRotation(bv-av,mag,lapDivide(g,mag));
            for(I i=0;i<n;i++)if(i!=p&&i!=q){
                LapWide u=lapWide(a.at(i,p)),v=lapWide(a.at(i,q));
                LapWide np=lapScale(u,h.c)-lapScale(lapConj(h.phase)*v,h.s);
                LapWide nq=lapScale(h.phase*u,h.s)+lapScale(v,h.c);
                a.set(i,p,lapNarrow<T>(np));a.set(p,i,lapNarrow<T>(lapConj(np)));
                a.set(i,q,lapNarrow<T>(nq));a.set(q,i,lapNarrow<T>(lapConj(nq)));
            }
            a.set(p,p,LapScalar<T>::make(av-h.t*mag,0));a.set(q,q,LapScalar<T>::make(bv+h.t*mag,0));
            a.set(p,q,T());a.set(q,p,T());lapRotateColumns(vec,p,q,h);
        }
    }
    if(!converged){
        converged=true;for(I i=0;i<n;i++)for(I j=i+1;j<n;j++)if(lapMag(lapWide(a.at(i,j)))>tol)converged=false;
    }
    if(!converged)return LapNoConvergence;
    for(I i=0;i<n;i++)w.set(i,LapScalar<T>::re(a.at(i,i))*scale);
    for(I i=0;i<n;i++){
        I p=i;for(I j=i+1;j<n;j++)if(w.at(j)<w.at(p))p=j;
        if(p!=i){double r=w.at(i);w.set(i,w.at(p));w.set(p,r);for(I j=0;j<n;j++){T v=z.at(j,i);z.set(j,i,z.at(j,p));z.set(j,p,v);}}
        if(!isfinite(w.at(i)))return LapNonFinite;
    }
    return LapOK;
}
template<class T> __device__ double lapColumnScale(LapReflectors<T> a,I p){
    double s=0;for(I i=0;i<a.rows();i++)s=fmax(s,lapComponent(lapWide(a.at(i,p))));return s;
}
template<class T> __device__ double lapColumnNorm(LapReflectors<T> a,I p){
    double scale=lapColumnScale(a,p);if(scale==0)return 0;
    double ss=0;for(I i=0;i<a.rows();i++){auto z=lapDivide(lapWide(a.at(i,p)),scale);ss+=z.re*z.re+z.im*z.im;}
    return scale*sqrt(ss);
}
template<class T> __device__ LapRotation lapSVDPair(LapReflectors<T> a,I p,I q,double tol){
    double sp=lapColumnScale(a,p),sq=lapColumnScale(a,q);
    if(sp==0||sq==0)return {1,0,0,LapWide(1),false};
    double ap=0,bq=0;LapWide g;
    for(I i=0;i<a.rows();i++){
        auto u=lapDivide(lapWide(a.at(i,p)),sp),v=lapDivide(lapWide(a.at(i,q)),sq);
        ap+=u.re*u.re+u.im*u.im;bq+=v.re*v.re+v.im*v.im;g=g+lapConj(u)*v;
    }
    double mag=lapMag(g);
    if(mag<=tol*sqrt(ap)*sqrt(bq))return {1,0,0,LapWide(1),false};
    double scale=fmax(sp,sq),rp=sp/scale,rq=sq/scale;
    auto h=lapRotation(bq*rq*rq-ap*rp*rp,mag*rp*rq,lapDivide(g,mag));h.active=true;return h;
}
template<class T> __device__ void lapSwapColumns(LapReflectors<T> a,I i,I j){
    for(I k=0;k<a.rows();k++){T v=a.at(k,i);a.set(k,i,a.at(k,j));a.set(k,j,v);}
}
template<class T> __device__ bool lapCompleteColumn(LapReflectors<T> a,I col){
    for(I basis=0;basis<a.rows();basis++){
        for(I i=0;i<a.rows();i++)a.set(i,col,T(i==basis?1:0));
        for(int pass=0;pass<2;pass++)for(I j=0;j<col;j++){
            LapWide dot;for(I i=0;i<a.rows();i++)dot=dot+lapConj(lapWide(a.at(i,j)))*lapWide(a.at(i,col));
            for(I i=0;i<a.rows();i++)a.set(i,col,lapNarrow<T>(lapWide(a.at(i,col))-lapWide(a.at(i,j))*dot));
        }
        double norm=lapColumnNorm(a,col);
        if(norm>0.5/sqrt(double(a.rows()))){
            for(I i=0;i<a.rows();i++)a.set(i,col,lapNarrow<T>(lapDivide(lapWide(a.at(i,col)),norm)));
            return true;
        }
    }
    return false;
}
template<class T> __device__ int lapSVD(LapMatrix<T> input,LapMatrix<T> u,LapMatrix<T> vh,LapVector<double> w,double tol,I sweeps){
    bool wide=input.m<input.n;
    LapReflectors<T> a{input,wide},v{wide?u:vh,!wide};
    v.a.identity();
    for(I i=0;i<a.rows();i++)for(I j=0;j<a.cols();j++)if(!lapFinite(a.at(i,j)))return LapNonFinite;
    bool converged=a.cols()<2;
    for(I sweep=0;sweep<sweeps&&!converged;sweep++){
        converged=true;
        for(I p=0;p<a.cols();p++)for(I q=p+1;q<a.cols();q++){
            auto h=lapSVDPair(a,p,q,tol);
            if(h.active){converged=false;lapRotateColumns(a,p,q,h);lapRotateColumns(v,p,q,h);}
        }
    }
    if(!converged){
        converged=true;for(I p=0;p<a.cols();p++)for(I q=p+1;q<a.cols();q++)if(lapSVDPair(a,p,q,tol).active)converged=false;
    }
    if(!converged)return LapNoConvergence;
    for(I j=0;j<a.cols();j++){double n=lapColumnNorm(a,j);if(!isfinite(n))return LapNonFinite;w.set(j,n);}
    for(I j=0;j<a.cols();j++){
        I p=j;for(I k=j+1;k<a.cols();k++)if(w.at(k)>w.at(p))p=k;
        if(p!=j){double tmp=w.at(j);w.set(j,w.at(p));w.set(p,tmp);lapSwapColumns(a,j,p);lapSwapColumns(v,j,p);}
        double norm=w.at(j);
        if(norm==0){if(!lapCompleteColumn(a,j))return LapNoConvergence;}
        else for(I i=0;i<a.rows();i++)a.set(i,j,lapNarrow<T>(lapDivide(lapWide(a.at(i,j)),norm)));
    }
    LapReflectors<T> out{wide?vh:u,wide};
    for(I j=0;j<a.cols();j++)for(I i=0;i<a.rows();i++)out.set(i,j,a.at(i,j));
    return LapOK;
}
template<class T> __device__ void lapEigenEntry(BLAS_PARAMS){
    LAP_SERIAL;auto a=LAP_MATRIX_A(T),z=LAP_MATRIX_B(T);
    auto w=LapVector<double>{PTR(double,offsets),(I)indices,inner};
    *PTR(int,aux)=lapEigen(a,z,w,(flags&1)!=0,alpha,(I)beta);
}
template<class T> __device__ void lapSVDEntry(BLAS_PARAMS){
    LAP_SERIAL;I k=lapMin(inner,cols);
    auto a=LAP_MATRIX_A(T),u=LapMatrix<T>{PTR(T,y),inner,k,ys,cs},vh=LapMatrix<T>{PTR(T,offsets),k,cols,br,bc};
    auto w=LapVector<double>{PTR(double,indices),(I)flags,k};
    *PTR(int,aux)=lapSVD(a,u,vh,w,alpha,(I)beta);
}
// Apply the truncated pseudoinverse to one RHS per launch. Each output
// row is independent, so it can be parallelized without extra storage.
// ABI: n output rows, inner input rows, cols singular-vector count.
template<class T> __device__ void lapSVDLeastSquares(BLAS_PARAMS){
    auto u=LapMatrix<T>{PTR(T,x),inner,cols,xs,rs};
    auto vh=LapMatrix<T>{PTR(T,offsets),cols,n,br,bc};
    auto sigma=LapVector<double>{PTR(double,indices),(I)flags,cols};
    T* b=PTR(T,aux);T* out=PTR(T,y);
    double cutoff=cols?alpha*sigma.at(0):0;
    LOOP{
        LapWide sum;
        for(I j=0;j<cols;j++){
            double value=sigma.at(j);
            if(value>cutoff){
                LapWide dot;
                for(I row=0;row<inner;row++)dot=dot+lapConj(lapWide(u.at(row,j)))*lapWide(b[row*cs]);
                sum=sum+lapConj(lapWide(vh.at(j,i)))*lapDivide(dot,value);
            }
        }
        out[i*ys]=lapNarrow<T>(sum);
    }
}
extern "C" __global__ void lap_svd_rank(BLAS_PARAMS){
    LAP_SERIAL;const double* sigma=PTR(double,x);I rank=0;
    if(inner){double cutoff=alpha*sigma[0];for(I i=0;i<inner;i++)if(sigma[i*xs]>cutoff)rank++;}
    *PTR(I,y)=rank;
}
#define LAP_SPECTRAL(T,S) \
extern "C" __global__ void lap_svd_lstsq_##S(BLAS_PARAMS){lapSVDLeastSquares<T>(BLAS_ARGS);} \
extern "C" __global__ void lap_heev_##S(BLAS_PARAMS){lapEigenEntry<T>(BLAS_ARGS);} \
extern "C" __global__ void lap_gesvd_##S(BLAS_PARAMS){lapSVDEntry<T>(BLAS_ARGS);}
LAP_SPECTRAL(float,f32)
LAP_SPECTRAL(double,f64)
LAP_SPECTRAL(BLASComplex<float>,c64)
LAP_SPECTRAL(BLASComplex<double>,c128)
#undef LAP_SPECTRAL
