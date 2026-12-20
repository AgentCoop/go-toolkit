#pragma once
#define TENSOR_MAP(T,S) \
extern "C" __global__ void tensor_map_##S(PARAMS(T)) { LOOP {I j=PTR(const int,indices)[i];PTR(T,y)[i]=j>=0&&j<inner?PTR(const T,x)[j]:T(0);}} \
extern "C" __global__ void tensor_map_adjoint_##S(PARAMS(T)) { LOOP {I a=PTR(const int,offsets)[i],b=PTR(const int,offsets)[i+1]; a=a<0?0:(a>cols?cols:a);b=b<0?0:(b>cols?cols:b);double v=PTR(T,y)[i];for(I j=a;j<b;++j){I k=PTR(const int,indices)[j];if(k>=0&&k<inner)v+=(double)PTR(const T,x)[k];}PTR(T,y)[i]=(T)v;}}
TENSOR_MAP(float,f32)
TENSOR_MAP(double,f64)
#undef TENSOR_MAP
