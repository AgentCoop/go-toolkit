#pragma once
template<class T> __device__ bool sortLess(T a,T b,bool desc){if(a!=a)return false;if(b!=b)return true;return desc?a>b:a<b;}
__device__ I sortMin(I a,I b){return a<b?a:b;}
template<class T> __device__ I sortValueRank(const T* p,I stride,I n,I i,I width,bool desc){
 I run=i/width,start=(run&~I(1))*width,mid=start+sortMin(width,n-start),end=mid+sortMin(width,n-mid);
 bool right=(run&1)!=0;T key=p[i*stride];I lo=right?start:mid,hi=right?mid:end,first=lo;
 // Left ties precede right ties (lower bound vs upper bound).
 while(lo<hi){I m=lo+(hi-lo)/2;T v=p[m*stride];bool before=right?!sortLess(key,v,desc):sortLess(v,key,desc);if(before)lo=m+1;else hi=m;}
 return start+(i-(right?mid:start))+(lo-first);
}
template<class T> __device__ I sortIndexRank(const T* keys,I ks,const I* p,I stride,I n,I i,I width,bool desc){
 I run=i/width,start=(run&~I(1))*width,mid=start+sortMin(width,n-start),end=mid+sortMin(width,n-mid);
 bool right=(run&1)!=0;T key=keys[p[i*stride]*ks];I lo=right?start:mid,hi=right?mid:end,first=lo;
 while(lo<hi){I m=lo+(hi-lo)/2;T v=keys[p[m*stride]*ks];bool before=right?!sortLess(key,v,desc):sortLess(v,key,desc);if(before)lo=m+1;else hi=m;}
 return start+(i-(right?mid:start))+(lo-first);
}
#define SORT(T,S) \
extern "C" __global__ void sort_values_##S(PARAMS(double)){LOOP{I j=inner?sortValueRank(PTR(T,x),xs,n,i,inner,cols!=0):i;PTR(T,y)[j*ys]=PTR(T,x)[i*xs];}} \
extern "C" __global__ void sort_indices_##S(PARAMS(double)){LOOP{I j=inner?sortIndexRank(PTR(T,x),xs,PTR(I,aux),rs,n,i,inner,cols!=0):i;PTR(I,y)[j*ys]=inner?PTR(I,aux)[i*rs]:i;}}
SORT(float,f32)
SORT(double,f64)
SORT(int32_t,i32)
SORT(int64_t,i64)
SORT(uint32_t,u32)
SORT(uint64_t,u64)
#undef SORT
