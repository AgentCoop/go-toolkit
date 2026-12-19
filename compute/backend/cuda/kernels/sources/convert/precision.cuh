#pragma once

extern "C" __global__ void convert_f32_f64(PARAMS(double)) {
 LOOP { PTR(double,y)[i*ys]=(double)PTR(float,x)[i*xs]; }
}
extern "C" __global__ void convert_f64_f32(PARAMS(float)) {
 LOOP { PTR(float,y)[i*ys]=(float)PTR(double,x)[i*xs]; }
}
