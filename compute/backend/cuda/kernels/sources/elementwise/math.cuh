#pragma once

#define TRANSFORM(T,S,NAME,EXPR) extern "C" __global__ void NAME##_##S(PARAMS(T)) { LOOP {double v=(double)PTR(T,x)[i*xs]; PTR(T,y)[i*ys]=(T)(EXPR);}}
#define MATH(T,S) \
 TRANSFORM(T,S,abs,fabs(v)) \
 TRANSFORM(T,S,sqrt,sqrt(v)) \
 TRANSFORM(T,S,exp,exp(v)) \
 TRANSFORM(T,S,log,log(v)) \
 TRANSFORM(T,S,reciprocal,1.0/v) \
 TRANSFORM(T,S,pow,pow(v,(double)alpha)) \
 TRANSFORM(T,S,clamp,v<alpha?alpha:(v>beta?beta:v))
MATH(float,f32)
MATH(double,f64)
