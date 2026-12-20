#pragma once
// Short rows use one logical CUDA worker per row. Wide rows use block
// reductions with deterministic order and double accumulators.
template<class T> __device__ I tensor_argmax(const T* a,I cols){I j=0;if(isnan((double)a[0]))return 0;for(I i=1;i<cols;++i){if(isnan((double)a[i]))return i;if(a[i]>a[j])j=i;}return j;}
template<class T> __device__ void tensor_stats(const T* a,I cols,I kind,double eps,double& mean,double& inv){
 mean=0; if(kind==1){for(I i=0;i<cols;++i)mean+=(double)a[i]/(double)cols;}
 double scale=0;for(I i=0;i<cols;++i){double z=fabs((double)a[i]-mean);if(isnan(z)){inv=z;return;}if(z>scale)scale=z;}
 if(scale==0){inv=1/sqrt(eps);return;}
 double sq=0;for(I i=0;i<cols;++i){double z=((double)a[i]-mean)/scale;sq+=z*z;}
 inv=1/hypot(scale*sqrt(sq/(double)cols),sqrt(eps));
}
template<class T> __device__ void tensor_row(T* y,const T* x,I cols,I kind,double eps,I i){
 const T* a=x+i*cols;
 if(kind==3){y[i]=a[tensor_argmax(a,cols)];return;}
 T* b=y+i*cols;
 if(kind==0){double m=a[tensor_argmax(a,cols)],sum=0;for(I j=0;j<cols;++j)sum+=exp((double)a[j]-m);double l=log(sum);for(I j=0;j<cols;++j)b[j]=(T)(((double)a[j]-m)-l);}
 else {double mean,inv;tensor_stats(a,cols,kind,eps,mean,inv);for(I j=0;j<cols;++j)b[j]=(T)(((double)a[j]-mean)*inv);}
}
template<class T> __device__ void tensor_row_back(T* y,const T* x,const T* g,I cols,I kind,double eps,I i){
 const T* a=x+i*cols;T* b=y+i*cols;
 if(kind==3){I m=tensor_argmax(a,cols);for(I j=0;j<cols;++j)b[j]=j==m?g[i]:T(0);return;}
 const T* q=g+i*cols;double sg=0;for(I j=0;j<cols;++j)sg+=(double)q[j];
 if(kind==0){for(I j=0;j<cols;++j)b[j]=(T)((double)q[j]-exp((double)a[j])*sg);return;}
 double mean,inv,dot=0;tensor_stats(a,cols,kind,eps,mean,inv);
 for(I j=0;j<cols;++j)dot+=(double)q[j]*((double)a[j]-mean)*inv;
 if(kind==2)sg=0;
 for(I j=0;j<cols;++j){double z=((double)a[j]-mean)*inv;b[j]=(T)(inv*((double)q[j]-sg/(double)cols-z*dot/(double)cols));}
}

// Shared-memory reductions use a fixed tree independent of scheduling.
// All threads participate in every barrier, including short final stripes.
__device__ double tensor_block_sum(double v,double* scratch){
 unsigned int tid=threadIdx.x;scratch[tid]=v;__syncthreads();
 for(unsigned int s=blockDim.x/2;s;s>>=1){if(tid<s)scratch[tid]+=scratch[tid+s];__syncthreads();}
 v=scratch[0];__syncthreads();return v;
}
__device__ double tensor_block_max(double v,double* scratch){
 unsigned int tid=threadIdx.x;scratch[tid]=v;__syncthreads();
 for(unsigned int s=blockDim.x/2;s;s>>=1){if(tid<s){double b=scratch[tid+s];if(isnan(b)||b>scratch[tid])scratch[tid]=b;}__syncthreads();}
 v=scratch[0];__syncthreads();return v;
}
__device__ bool tensor_better(double v,I i,double best,I j,I cols){
 if(i==cols)return false;if(j==cols)return true;
 if(isnan(v))return !isnan(best)||i<j;
 if(isnan(best))return false;
 return v>best||(v==best&&i<j);
}
template<class T> __device__ I tensor_block_argmax(const T* a,I cols,double* scratch,I* ids){
 unsigned int tid=threadIdx.x;double v=0;I j=cols;
 for(I k=tid;k<cols;k+=blockDim.x){double u=(double)a[k];if(tensor_better(u,k,v,j,cols)){v=u;j=k;}}
 scratch[tid]=v;ids[tid]=j;__syncthreads();
 for(unsigned int s=blockDim.x/2;s;s>>=1){
  if(tid<s&&tensor_better(scratch[tid+s],ids[tid+s],scratch[tid],ids[tid],cols)){scratch[tid]=scratch[tid+s];ids[tid]=ids[tid+s];}
  __syncthreads();
 }
 j=ids[0];__syncthreads();return j;
}
template<class T> __device__ void tensor_block_stats(const T* a,I cols,I kind,double eps,double* scratch,double& mean,double& inv){
 mean=0;unsigned int tid=threadIdx.x;
 if(kind==1){double m=0;for(I j=tid;j<cols;j+=blockDim.x)m+=(double)a[j]/(double)cols;mean=tensor_block_sum(m,scratch);}
 double local=0;for(I j=tid;j<cols;j+=blockDim.x){double v=fabs((double)a[j]-mean);if(isnan(v)||v>local)local=v;}
 double scale=tensor_block_max(local,scratch);
 if(scale==0){inv=1/sqrt(eps);return;}
 double sq=0;for(I j=tid;j<cols;j+=blockDim.x){double z=((double)a[j]-mean)/scale;sq+=z*z;}
 sq=tensor_block_sum(sq,scratch);inv=1/hypot(scale*sqrt(sq/(double)cols),sqrt(eps));
}
template<class T> __device__ void tensor_block_row(T* y,const T* x,I cols,I kind,double eps,I row,double* scratch,I* ids){
 unsigned int tid=threadIdx.x;const T* a=x+row*cols;
 if(kind==3){I j=tensor_block_argmax(a,cols,scratch,ids);if(tid==0)y[row]=a[j];return;}
 T* b=y+row*cols;
 if(kind==0){
  double m=a[tensor_block_argmax(a,cols,scratch,ids)],sum=0;
  for(I j=tid;j<cols;j+=blockDim.x)sum+=exp((double)a[j]-m);
  double l=log(tensor_block_sum(sum,scratch));
  for(I j=tid;j<cols;j+=blockDim.x)b[j]=(T)(((double)a[j]-m)-l);
 }else{
  double mean,inv;tensor_block_stats(a,cols,kind,eps,scratch,mean,inv);
  for(I j=tid;j<cols;j+=blockDim.x)b[j]=(T)(((double)a[j]-mean)*inv);
 }
}
template<class T> __device__ void tensor_block_back(T* y,const T* x,const T* g,I cols,I kind,double eps,I row,double* scratch,I* ids){
 unsigned int tid=threadIdx.x;const T* a=x+row*cols;T* b=y+row*cols;
 if(kind==3){I k=tensor_block_argmax(a,cols,scratch,ids);for(I j=tid;j<cols;j+=blockDim.x)b[j]=j==k?g[row]:T(0);return;}
 const T* q=g+row*cols;double sg=0;
 if(kind!=2){for(I j=tid;j<cols;j+=blockDim.x)sg+=(double)q[j];sg=tensor_block_sum(sg,scratch);}
 if(kind==0){for(I j=tid;j<cols;j+=blockDim.x)b[j]=(T)((double)q[j]-exp((double)a[j])*sg);return;}
 double mean,inv,dot=0;tensor_block_stats(a,cols,kind,eps,scratch,mean,inv);
 for(I j=tid;j<cols;j+=blockDim.x)dot+=(double)q[j]*((double)a[j]-mean)*inv;
 dot=tensor_block_sum(dot,scratch);
 for(I j=tid;j<cols;j+=blockDim.x){double z=((double)a[j]-mean)*inv;b[j]=(T)(inv*((double)q[j]-sg/(double)cols-z*dot/(double)cols));}
}
#define TENSOR_ROWS(T,S) \
extern "C" __global__ void tensor_rows_##S(PARAMS(T)){ \
 if(br==0){LOOP {tensor_row(PTR(T,y),PTR(const T,x),cols,inner,(double)alpha,i);}return;} \
 __shared__ double scratch[256];__shared__ I ids[256]; \
 for(I row=blockIdx.x;row<br;row+=gridDim.x){tensor_block_row(PTR(T,y),PTR(const T,x),cols,inner,(double)alpha,row,scratch,ids);__syncthreads();}} \
extern "C" __global__ void tensor_rows_backward_##S(PARAMS(T)){ \
 if(br==0){LOOP {tensor_row_back(PTR(T,y),PTR(const T,x),PTR(const T,aux),cols,inner,(double)alpha,i);}return;} \
 __shared__ double scratch[256];__shared__ I ids[256]; \
 for(I row=blockIdx.x;row<br;row+=gridDim.x){tensor_block_back(PTR(T,y),PTR(const T,x),PTR(const T,aux),cols,inner,(double)alpha,row,scratch,ids);__syncthreads();}}
TENSOR_ROWS(float,f32)
TENSOR_ROWS(double,f64)
#undef TENSOR_ROWS
