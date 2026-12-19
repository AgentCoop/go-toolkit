#pragma once
#include <limits.h>
template<class T> struct ScanValue{
 __device__ static T id(I op){return op==0?T(0):op==1?T(1):op==2?T(INFINITY):T(-INFINITY);}
 __device__ static T combine(T a,T b,I op){if(op==0)return a+b;if(op==1)return a*b;if(isnan(a))return a;if(isnan(b))return b;return op==2?fmin(a,b):fmax(a,b);}
};
template<class R> struct ScanValue<BLASComplex<R>>{
 using T=BLASComplex<R>;
 __device__ static T id(I op){return T(op==1?1:0);}
 __device__ static T combine(T a,T b,I op){return op==1?a*b:a+b;}
};
template<> struct ScanValue<int32_t>{
 __device__ static int32_t id(I op){return op==0?0:op==1?1:op==2?INT_MAX:INT_MIN;}
 __device__ static int32_t combine(int32_t a,int32_t b,I op){return op==0?int32_t(uint32_t(a)+uint32_t(b)):op==1?int32_t(uint32_t(a)*uint32_t(b)):op==2?(a<b?a:b):(a>b?a:b);}
};
template<> struct ScanValue<int64_t>{
 __device__ static int64_t id(I op){return op==0?0:op==1?1:op==2?INT64_MAX:INT64_MIN;}
 __device__ static int64_t combine(int64_t a,int64_t b,I op){return op==0?int64_t(uint64_t(a)+uint64_t(b)):op==1?int64_t(uint64_t(a)*uint64_t(b)):op==2?(a<b?a:b):(a>b?a:b);}
};
template<> struct ScanValue<uint32_t>{
 __device__ static uint32_t id(I op){return op==1?1:op==2?UINT32_MAX:0;}
 __device__ static uint32_t combine(uint32_t a,uint32_t b,I op){return op==0?a+b:op==1?a*b:op==2?(a<b?a:b):(a>b?a:b);}
};
template<> struct ScanValue<uint64_t>{
 __device__ static uint64_t id(I op){return op==1?1:op==2?UINT64_MAX:0;}
 __device__ static uint64_t combine(uint64_t a,uint64_t b,I op){return op==0?a+b:op==1?a*b:op==2?(a<b?a:b):(a>b?a:b);}
};
// One cooperative block, tiled across the logical vector. The original
// head bit determines exclusivity; accumulated head bits prevent combining
// partials across segments. In-place input is read before each tile writes.
template<class T> __device__ void prefixScan(T* y,I ys,const T* x,I xs,I n,const int32_t* heads,I hs,I op,bool exclusive){
 __shared__ __align__(16) unsigned char raw[256*sizeof(T)];
 __shared__ int flags[256];
 T* vals=reinterpret_cast<T*>(raw);unsigned t=threadIdx.x;
 T identity=ScanValue<T>::id(op),carry=identity;
 for(I base=0;base<n;){
  unsigned len=(unsigned)((n-base)<blockDim.x?(n-base):blockDim.x);bool active=t<len;
  bool head=active&&heads&&heads[(base+t)*hs]!=0;
  T v=active?x[(base+t)*xs]:identity;
  T prev=carry;
  if(t==0&&!head)v=ScanValue<T>::combine(carry,v,op);
  vals[t]=v;flags[t]=head||t==0;__syncthreads();
  for(unsigned j=1;j<blockDim.x;j*=2){
   T u=vals[t];int h=flags[t];
   if(t>=j){if(!h)u=ScanValue<T>::combine(vals[t-j],u,op);h|=flags[t-j];}
   __syncthreads();vals[t]=u;flags[t]=h;__syncthreads();
  }
  carry=vals[len-1];
  if(active){T out=exclusive?(head?identity:t==0?prev:vals[t-1]):vals[t];y[(base+t)*ys]=out;}
  __syncthreads();base+=len;
 }
}
#define SCAN(T,S) extern "C" __global__ void prefix_scan_##S(PARAMS(double)){prefixScan(PTR(T,y),ys,PTR(T,x),xs,inner,bc?PTR(int32_t,indices):nullptr,rs,cols,br!=0);}
SCAN(float,f32)
SCAN(double,f64)
SCAN(BLASComplex<float>,c64)
SCAN(BLASComplex<double>,c128)
SCAN(int32_t,i32)
SCAN(int64_t,i64)
SCAN(uint32_t,u32)
SCAN(uint64_t,u64)
#undef SCAN
