#pragma once

__device__ U mix64(U v) { v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;return v^(v>>31); }
const U step64=0x9e3779b97f4a7c15ULL;
#define RANDOM(T,S,BITS,SHIFT) \
extern "C" __global__ void uniform_##S(PARAMS(T)) { LOOP {U a=mix64(offsets+step64*((U)i+1));PTR(T,y)[i*ys]=(T)((double)(a>>SHIFT)*BITS);}} \
extern "C" __global__ void normal_##S(PARAMS(T)) { LOOP {U a=mix64(offsets+step64*(2*(U)i+1));U b=mix64(offsets+step64*(2*(U)i+2));double u=((double)(a>>11)+1.0)*0x1p-53;double v=(double)(b>>11)*0x1p-53;PTR(T,y)[i*ys]=(T)(sqrt(-2.0*log(u))*cos(6.2831853071795864769*v));}}
RANDOM(float,f32,0x1p-24,40)
RANDOM(double,f64,0x1p-53,11)
