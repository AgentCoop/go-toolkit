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
// One validation lane checks every non-unit diagonal before any RHS is
// changed. The following solve launches independent lanes on the same queue.
template<class T> __device__ void l3TriCheck(L3_PARAMS){
    if(blockIdx.x||threadIdx.x)return;
    int* status=PTR(int,aux);*status=0;
    T al=L3Traits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
    if(!(al==T{})&&!(flags&L3Unit)){
        const T* a=PTR(T,x);
        for(I i=0;i<inner;i++)if(a[i*xs+i*rs]==T{}){*status=1;return;}
    }
}
template<class T,bool Solve>
__device__ void l3Triangular(L3_PARAMS){
    T* b=PTR(T,y);const T* a=PTR(T,x);
    T al=L3Traits<T>::coefficient(alpha,__longlong_as_double((I)offsets));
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

#define L3_ARGS n,y,ys,x,xs,alpha,beta,aux,cols,rs,cs,inner,br,bc,offsets,indices,flags
#define L3_ENTRIES(T,S) \
extern "C" __global__ void l3_gemm_##S(L3_PARAMS){l3Product<T,false,false>(L3_ARGS);} \
extern "C" __global__ void l3_symm_##S(L3_PARAMS){l3Product<T,true,false>(L3_ARGS);} \
extern "C" __global__ void l3_hemm_##S(L3_PARAMS){l3Product<T,true,true>(L3_ARGS);} \
extern "C" __global__ void l3_syrk_##S(L3_PARAMS){l3Rank<T,false,false>(L3_ARGS);} \
extern "C" __global__ void l3_syr2k_##S(L3_PARAMS){l3Rank<T,true,false>(L3_ARGS);} \
extern "C" __global__ void l3_herk_##S(L3_PARAMS){l3Rank<T,false,true>(L3_ARGS);} \
extern "C" __global__ void l3_her2k_##S(L3_PARAMS){l3Rank<T,true,true>(L3_ARGS);} \
extern "C" __global__ void l3_trmm_##S(L3_PARAMS){l3Triangular<T,false>(L3_ARGS);} \
extern "C" __global__ void l3_tri_check_##S(L3_PARAMS){l3TriCheck<T>(L3_ARGS);} \
extern "C" __global__ void l3_trsm_##S(L3_PARAMS){l3Triangular<T,true>(L3_ARGS);}
L3_ENTRIES(float,f32)
L3_ENTRIES(double,f64)
L3_ENTRIES(L3Complex<float>,c64)
L3_ENTRIES(L3Complex<double>,c128)
#undef L3_ENTRIES
#undef L3_ARGS
#undef L3_PARAMS
