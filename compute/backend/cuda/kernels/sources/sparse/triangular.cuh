#pragma once

// Reference sparse triangular solve; missing/zero non-unit diagonals
// return a status without mutating the RHS. Structure is canonical CSR.
#define TRSV(T,S) \
extern "C" __global__ void sparse_trsv_##S(PARAMS(T)){ \
 if(blockIdx.x||threadIdx.x)return;int* status=PTR(int,aux);*status=0; \
 const int* off=PTR(const int,offsets);const int* idx=PTR(const int,indices);const T* v=PTR(const T,x);T* rhs=PTR(T,y); \
 if(!br){for(I i=0;i<inner;i++){T diag=0;for(int j=off[i];j<off[i+1];j++)if(idx[j]==i){diag=v[j*xs];break;}if(diag==0){*status=1;return;}}} \
 for(I k=0;k<inner;k++){I i=cols?inner-1-k:k;T sum=rhs[i*ys],diag=1;for(int j=off[i];j<off[i+1];j++){I c=idx[j];if(c==i&&!br)diag=v[j*xs];else if((!cols&&c<i)||(cols&&c>i))sum-=v[j*xs]*rhs[c*ys];}rhs[i*ys]=sum/diag;}}
TRSV(float,f32)
TRSV(double,f64)
