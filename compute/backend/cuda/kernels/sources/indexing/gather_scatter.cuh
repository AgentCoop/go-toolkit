#pragma once

// Checked indexed operations use a single thread as a deterministic
// reference path: all indices are validated before any output is written.
#define INDEXED(T,S,NAME,SCATTER) \
extern "C" __global__ void NAME##_##S(PARAMS(T)) { \
 if(blockIdx.x||threadIdx.x) return; int* status=PTR(int,aux); *status=0; \
 const int* idx=PTR(const int,indices); for(I i=0;i<inner;i++){I j=idx[i*rs]; if(j<0||j>=cols){*status=1;return;}} \
 for(I i=0;i<inner;i++){I j=idx[i*rs];if(SCATTER)PTR(T,y)[j*ys]=PTR(T,x)[i*xs];else PTR(T,y)[i*ys]=PTR(T,x)[j*xs];}}
INDEXED(float,f32,gather,false)
INDEXED(double,f64,gather,false)
INDEXED(float,f32,scatter,true)
INDEXED(double,f64,scatter,true)
