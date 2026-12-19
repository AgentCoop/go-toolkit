#pragma once

#include <math.h>
#include <stdint.h>
using U = unsigned long long;
using I = long long;
#define PARAMS(T) I n,U y,I ys,U x,I xs,T alpha,T beta,U aux,I cols,I rs,I cs,I inner,I br,I bc,U offsets,U indices
#define LOOP for(I i=(I)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(I)gridDim.x*blockDim.x)
#define PTR(T,p) reinterpret_cast<T*>(p)
