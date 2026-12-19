#pragma once

// Device-resident Givens parameter generation. Inputs and outputs are
// small strided vectors; no data is read back by the host.
template<class T,bool Complex> __device__ void l1Rotg(T* y,I ys,const T* x,I xs){
 if(threadIdx.x||blockIdx.x)return;
 T a=x[0],b=x[xs],s{},r{},z{};double c=1;
 double ar=numericReal(a),ai=numericImag(a),br=numericReal(b),bi=numericImag(b);
 if(Complex){
  if(b==T(0)){r=a;}
  else if(a==T(0)){c=0;s=T(1);r=b;}
  else{
   double scale=fmax(fmax(fabs(ar),fabs(ai)),fmax(fabs(br),fabs(bi)));
   double ax=hypot(ar/scale,ai/scale),byr=br/scale,byi=bi/scale,norm=hypot(ax,hypot(byr,byi));
   double ascale=fmax(fabs(ar),fabs(ai)),pr=ar/ascale,pi=ai/ascale,pnorm=hypot(pr,pi);pr/=pnorm;pi/=pnorm;
   c=ax/norm;
   s=BLASTraits<T>::coefficient((pr*byr+pi*byi)/norm,(pi*byr-pr*byi)/norm);
   r=BLASTraits<T>::coefficient((pr*norm)*scale,(pi*norm)*scale);
  }
 }else{
  double scale=(isnan(ar)||isnan(br))?NAN:fmax(fabs(ar),fabs(br));
  if(scale!=0){
   double norm=copysign(hypot(ar/scale,br/scale),fabs(ar)>fabs(br)?ar:br);
   c=(ar/scale)/norm;double sn=(br/scale)/norm;
   s=BLASTraits<T>::coefficient(sn,0);
   r=BLASTraits<T>::coefficient(scale*norm,0);
   z=BLASTraits<T>::coefficient(fabs(ar)>fabs(br)?sn:c!=0?1/c:1,0);
  }
 }
 y[0]=BLASTraits<T>::coefficient(c,0);y[ys]=s;y[2*ys]=r;y[3*ys]=z;
}
template<class T> __device__ void l1RotFrom(I n,T* x,I xs,T* y,I ys,const T* p,I ps){
 T c=BLASTraits<T>::real(p[0]),s=p[ps],cs=BLASTraits<T>::conj(s);
 LOOP{T u=x[i*xs],v=y[i*ys];x[i*xs]=BLASTraits<T>::scaleReal(u,c)+s*v;y[i*ys]=BLASTraits<T>::scaleReal(v,c)-cs*u;}
}
template<class T> __device__ void l1Rotmg(T* out,I os,const T* in,I is,int* status){
 if(threadIdx.x||blockIdx.x)return;*status=0;
 double d1=in[0],d2=in[is],x1=in[2*is],y1=in[3*is],h11=0,h12=0,h21=0,h22=0;
 if(!isfinite(d1)||!isfinite(d2)||!isfinite(x1)||!isfinite(y1)){*status=1;return;}
 if(d1<0){d1=d2=x1=0;}
 else{
  double p2=d2*y1;
  if(p2==0){h11=h22=1;}
  else{
   double p1=d1*x1,q1=p1*x1,q2=p2*y1;
   if(!isfinite(q1)||!isfinite(q2)){*status=1;return;}
   if(fabs(q1)>fabs(q2)){
    h11=h22=1;h21=-y1/x1;h12=p2/p1;
    double u=1-h12*h21;
    if(u<=0){d1=d2=x1=h11=h12=h21=h22=0;}
    else{d1/=u;d2/=u;x1*=u;}
   }else if(q2<0){d1=d2=x1=0;}
   else{
    h11=p1/p2;h12=1;h21=-1;h22=x1/y1;
    double u=1+h11*h22,tmp=d2/u;d2=d1/u;d1=tmp;x1=y1*u;
   }
   if(!isfinite(d1)||!isfinite(d2)||!isfinite(x1)){*status=1;return;}
   const double gam=4096.0,gamsq=gam*gam;
   while(d1!=0&&(d1<=1/gamsq||d1>=gamsq)){
    if(d1<=1/gamsq){d1*=gamsq;x1/=gam;h11/=gam;h12/=gam;}
    else{d1/=gamsq;x1*=gam;h11*=gam;h12*=gam;}
   }
   while(d2!=0&&(fabs(d2)<=1/gamsq||fabs(d2)>=gamsq)){
    if(fabs(d2)<=1/gamsq){d2*=gamsq;h21/=gam;h22/=gam;}
    else{d2/=gamsq;h21*=gam;h22*=gam;}
   }
  }
 }
 T v[7]={T(d1),T(d2),T(x1),T(h11),T(h12),T(h21),T(h22)};
 for(int i=0;i<7;i++)if(!isfinite(v[i])){*status=1;return;}
 for(int i=0;i<7;i++)out[i*os]=v[i];
}
template<class T> __device__ void l1RotmFrom(I n,T* x,I xs,T* y,I ys,const T* p,I ps){
 T a=p[3*ps],b=p[4*ps],c=p[5*ps],d=p[6*ps];
 LOOP{T u=x[i*xs],v=y[i*ys];x[i*xs]=a*u+b*v;y[i*ys]=c*u+d*v;}
}
#define L1_GENERATE(T,S,C) \
extern "C" __global__ void l1_rotg_##S(BLAS_PARAMS){l1Rotg<T,C>(PTR(T,y),ys,PTR(T,x),xs);} \
extern "C" __global__ void l1_rot_from_##S(BLAS_PARAMS){l1RotFrom(n,PTR(T,x),xs,PTR(T,y),ys,PTR(T,aux),cs);}
L1_GENERATE(float,f32,false)
L1_GENERATE(double,f64,false)
L1_GENERATE(BLASComplex<float>,c64,true)
L1_GENERATE(BLASComplex<double>,c128,true)
#undef L1_GENERATE
#define L1_MODIFIED(T,S) \
extern "C" __global__ void l1_rotmg_##S(BLAS_PARAMS){l1Rotmg(PTR(T,y),ys,PTR(T,x),xs,PTR(int,aux));} \
extern "C" __global__ void l1_rotm_from_##S(BLAS_PARAMS){l1RotmFrom(n,PTR(T,x),xs,PTR(T,y),ys,PTR(T,aux),cs);}
L1_MODIFIED(float,f32)
L1_MODIFIED(double,f64)
#undef L1_MODIFIED
