#pragma once
// Cooperative sum/product/mean and truth counts. Statistics use stable
// scaling or Welford updates in logical order for the reference backend.
template<class T> __device__ void redValue(T* y,const T* x,I n,I xs,int op){
 __shared__ double re[256],im[256];unsigned t=threadIdx.x;
 T a=T(op==1?1:0);
 for(I i=t;i<n;i+=blockDim.x){T v=x[i*xs];if(op==1)a=a*v;else if(op==2)a=a+v/T(n);else a=a+v;}
 re[t]=numericReal(a);im[t]=numericImag(a);__syncthreads();
 for(unsigned j=blockDim.x/2;j;j>>=1){
  if(t<j){T u=BLASTraits<T>::coefficient(re[t],im[t]),v=BLASTraits<T>::coefficient(re[t+j],im[t+j]);T z=op==1?u*v:u+v;re[t]=numericReal(z);im[t]=numericImag(z);}__syncthreads();
 }
 if(t==0)*y=BLASTraits<T>::coefficient(re[0],im[0]);
}
template<class T> __device__ void redCount(I* y,const T* x,I n,I xs,I op){
 __shared__ I values[256];unsigned t=threadIdx.x;I a=0;
 for(I i=t;i<n;i+=blockDim.x)a+=!(x[i*xs]==T(0));
 values[t]=a;__syncthreads();for(unsigned j=blockDim.x/2;j;j>>=1){if(t<j)values[t]+=values[t+j];__syncthreads();}
 if(t==0)*y=op==0?values[0]:op==1?values[0]==n:values[0]!=0;
}
__device__ void redScale(double v,double &scale,double &ssq){
 v=fabs(v);if(isnan(v)){scale=NAN;return;}if(isnan(scale))return;if(isinf(v)){scale=INFINITY;ssq=1;return;}if(isinf(scale)||v==0)return;
 if(v>scale){double q=scale/v;ssq=1+ssq*q*q;scale=v;}else{double q=v/scale;ssq+=q*q;}
}
template<class T> __device__ double redStats(const T* x,I n,I xs,I op,I ddof){
 double a=0,b=0,m2=0,scale=0,ssq=0;
 if(op==4){
  double peak=-INFINITY;for(I i=0;i<n;i++){double v=numericReal(x[i*xs]);if(isnan(v))return NAN;peak=fmax(peak,v);}
  if(isinf(peak))return peak;for(I i=0;i<n;i++)m2+=exp(numericReal(x[i*xs])-peak);return peak+log(m2);
 }
 for(I i=0;i<n;i++){T v=x[i*xs];double r=numericReal(v),j=numericImag(v);
  if(op<=1){if(!isfinite(r)||!isfinite(j))return NAN;double dr=r-a,di=j-b;a+=dr/(i+1);b+=di/(i+1);m2+=dr*(r-a)+di*(j-b);}
  else{redScale(r,scale,ssq);redScale(j,scale,ssq);}
 }
 if(op<=1){double v=m2/(n-ddof);if(isnan(v))return v;v=fmax(0.,v);return op==0?v:sqrt(v);}
 if(op==2)return scale*sqrt(ssq/n);
 return scale*(scale*ssq);
}
#define RED_CORE(T,S) \
extern "C" __global__ void red_sum_##S(PARAMS(double)){redValue(PTR(T,y),PTR(T,x),inner,xs,0);} \
extern "C" __global__ void red_product_##S(PARAMS(double)){redValue(PTR(T,y),PTR(T,x),inner,xs,1);} \
extern "C" __global__ void red_mean_##S(PARAMS(double)){redValue(PTR(T,y),PTR(T,x),inner,xs,2);} \
extern "C" __global__ void red_count_##S(PARAMS(double)){redCount(PTR(I,y),PTR(T,x),inner,xs,cols);} \
extern "C" __global__ void red_stats_##S(PARAMS(double)){if(!threadIdx.x&&!blockIdx.x)*PTR(double,y)=redStats(PTR(T,x),inner,xs,cols,br);} \
extern "C" __global__ void red_extrema_##S(PARAMS(double)){if(threadIdx.x||blockIdx.x)return;I best=0;T v=PTR(T,x)[0];double b=numericReal(v);for(I i=1;i<inner;i++){T q=PTR(T,x)[i*xs];double a=numericReal(q);if(!isnan(b)&&(isnan(a)||(cols?a>b:a<b))){best=i;b=a;v=q;}}*PTR(T,y)=v;*PTR(I,indices)=best;}
RED_CORE(float,f32)
RED_CORE(double,f64)
RED_CORE(BLASComplex<float>,c64)
RED_CORE(BLASComplex<double>,c128)
#undef RED_CORE
