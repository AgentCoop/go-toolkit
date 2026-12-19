#pragma once
template<class T> __device__ T ewNeg(T v){return -v;}
template<class R> __device__ BLASComplex<R> ewNeg(BLASComplex<R> v){return {-v.re,-v.im};}
#define EW_BASIC(T,S) \
extern "C" __global__ void ew_arith_##S(PARAMS(double)){LOOP{T a=PTR(T,x)[i*xs],b=PTR(T,aux)[i*rs],v;switch(inner){case 0:v=a+b;break;case 1:v=a-b;break;case 2:v=a*b;break;default:v=a/b;}PTR(T,y)[i*ys]=v;}} \
extern "C" __global__ void ew_unary_##S(PARAMS(double)){LOOP{T a=PTR(T,x)[i*xs],v;switch(inner){case 0:v=ewNeg(a);break;case 1:v=a*a;break;case 2:v=BLASTraits<T>::conj(a);break;default:v=T(1)/a;}PTR(T,y)[i*ys]=v;}} \
extern "C" __global__ void ew_pred_##S(PARAMS(double)){LOOP{T a=PTR(T,x)[i*xs];double r=numericReal(a),j=numericImag(a);bool nan=isnan(r)||isnan(j),inf=isinf(r)||isinf(j);PTR(int32_t,y)[i*ys]=inner==0?nan:inner==1?inf:inner==2?!nan&&!inf:r!=0||j!=0;}} \
extern "C" __global__ void ew_eq_##S(PARAMS(double)){LOOP{PTR(int32_t,y)[i*ys]=(PTR(T,x)[i*xs]==PTR(T,aux)[i*rs])!=(inner!=0);}} \
extern "C" __global__ void ew_where_##S(PARAMS(double)){LOOP{PTR(T,y)[i*ys]=PTR(int32_t,indices)[i*cs]?PTR(T,x)[i*xs]:PTR(T,aux)[i*rs];}} \
extern "C" __global__ void ew_component_##S(PARAMS(double)){LOOP{T a=PTR(T,x)[i*xs];double r=numericReal(a),j=numericImag(a);PTR(double,y)[i*ys]=inner==0?hypot(r,j):inner==1?r:inner==2?j:atan2(j,r);}}
EW_BASIC(float,f32)
EW_BASIC(double,f64)
EW_BASIC(BLASComplex<float>,c64)
EW_BASIC(BLASComplex<double>,c128)
#undef EW_BASIC
__device__ double numericRealalUnary(double v,I op){switch(op){case 0:return cbrt(v);
case 1:return 1.0/sqrt(v);
case 2:return exp2(v);
case 3:return expm1(v);
case 4:return log2(v);
case 5:return log10(v);
case 6:return log1p(v);
case 7:return sin(v);
case 8:return cos(v);
case 9:return tan(v);
case 10:return asin(v);
case 11:return acos(v);
case 12:return atan(v);
case 13:return sinh(v);
case 14:return cosh(v);
case 15:return tanh(v);
case 16:return asinh(v);
case 17:return acosh(v);
case 18:return atanh(v);
case 19:return floor(v);
case 20:return ceil(v);
case 21:return trunc(v);
case 22:return round(v);
case 23:return rint(v);
case 24:return isnan(v)||v==0?v:copysign(1.0,v);
case 25:return erf(v);
case 26:return erfc(v);
case 27:return tgamma(v);
case 28:return v<0?0.0:v;
case 29:return v>=0?1.0/(1.0+exp(-v)):exp(v)/(1.0+exp(v));
case 30:return fmax(v,0.0)+log1p(exp(-fabs(v)));
case 31:return v==-INFINITY?-0.0:v*(v>=0?1.0/(1.0+exp(-v)):exp(v)/(1.0+exp(v)));}return NAN;}
__device__ double numericRealalBinary(double x,double y,I op){switch(op){case 0:return isnan(x)||isnan(y)?NAN:fmin(x,y);
case 1:return isnan(x)||isnan(y)?NAN:fmax(x,y);
case 2:return fmod(x,y);
case 3:return remainder(x,y);
case 4:return atan2(x,y);
case 5:return hypot(x,y);
case 6:return pow(x,y);
case 7:return copysign(x,y);}return NAN;}
#define EW_REAL(T,S) \
extern "C" __global__ void ew_real_unary_##S(PARAMS(double)){LOOP{PTR(T,y)[i*ys]=T(numericRealalUnary(double(PTR(T,x)[i*xs]),inner));}} \
extern "C" __global__ void ew_real_binary_##S(PARAMS(double)){LOOP{PTR(T,y)[i*ys]=T(numericRealalBinary(double(PTR(T,x)[i*xs]),double(PTR(T,aux)[i*rs]),inner));}} \
extern "C" __global__ void ew_compare_##S(PARAMS(double)){LOOP{T a=PTR(T,x)[i*xs],b=PTR(T,aux)[i*rs];PTR(int32_t,y)[i*ys]=inner==0?a<b:inner==1?a<=b:inner==2?a>b:a>=b;}}
EW_REAL(float,f32)
EW_REAL(double,f64)
#undef EW_REAL

extern "C" __global__ void ew_mask_i32(PARAMS(double)){LOOP{bool a=PTR(int32_t,x)[i*xs]!=0,b=PTR(int32_t,aux)[i*rs]!=0;PTR(int32_t,y)[i*ys]=inner==0?a&&b:inner==1?a||b:inner==2?a!=b:!a;}}
