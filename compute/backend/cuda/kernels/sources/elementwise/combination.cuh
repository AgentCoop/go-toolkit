#pragma once
// The by-value launch block mirrors combination_params in native_linux.go.
struct CombinationParams {
 I n; U y; I ys,count;
 U x[8]; I strides[8]; double re[8],im[8];
 U valid;
};
static_assert(sizeof(CombinationParams)==296,"combination parameter ABI");

// Unroll the bounded term loop so coefficients and addresses have static
// indices. Avoid a dynamically indexed per-thread local array.
template<class T, bool Check> __device__ void linearCombination(CombinationParams p) {
 bool ok=true;
 for(I i=(I)blockIdx.x*blockDim.x+threadIdx.x;i<p.n;i+=(I)gridDim.x*blockDim.x){
  T q=T(0);
  #pragma unroll
  for(int j=0;j<8;j++){
   if(j<p.count){
    T a=BLASTraits<T>::coefficient(p.re[j],p.im[j]);
    if(!(a==T(0))) q=q+a*PTR(T,p.x[j])[i*p.strides[j]];
   }
  }
  PTR(T,p.y)[i*p.ys]=q;
  if(Check) ok=ok&&isfinite(numericReal(q))&&isfinite(numericImag(q));
 }
 // A caller-initialized predicate is sticky across launches. A single
 // atomic per failing block avoids contending for valid outputs.
 if(Check && !__syncthreads_and(ok) && threadIdx.x==0)
  atomicExch(PTR(unsigned long long,p.valid),0ULL);
}
#define COMB(T,S) \
extern "C" __global__ void linear_combination_##S(CombinationParams p){linearCombination<T,false>(p);} \
extern "C" __global__ void linear_combination_checked_##S(CombinationParams p){linearCombination<T,true>(p);}
COMB(float,f32)
COMB(double,f64)
COMB(BLASComplex<float>,c64)
COMB(BLASComplex<double>,c128)
#undef COMB
