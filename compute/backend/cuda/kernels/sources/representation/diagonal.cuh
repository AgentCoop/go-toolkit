#pragma once

#define DIAGONAL(T,S) \
extern "C" __global__ void diagonal_##S(PARAMS(T)){ \
 const int* off=PTR(const int,offsets);const int* idx=PTR(const int,indices); \
 LOOP {T v=0;for(int j=off[i];j<off[i+1];j++){if(idx[j]==i){v=PTR(T,x)[j*xs];break;}}PTR(T,y)[i*ys]=v;}}
DIAGONAL(float,f32)
DIAGONAL(double,f64)
