#pragma once
#define DROPOUT(T,S) \
extern "C" __global__ void tensor_dropout_mask_##S(PARAMS(T)){ LOOP {double v=(double)(mix64(offsets+step64*((U)i+1))>>11)*0x1p-53;PTR(T,y)[i]=v<(double)alpha?T(0):(T)(1/(1-(double)alpha));}}
DROPOUT(float,f32)
DROPOUT(double,f64)
#undef DROPOUT
