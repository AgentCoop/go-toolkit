#pragma once

enum : U { L3Upper=1,L3Right=2,L3Unit=4,L3ConjA=8,L3ConjB=16 };
template<class T> __device__ T l3At(const T* p,I i,I j,I r,I c,bool conj){
    T v=p[i*r+j*c];return conj?BLASTraits<T>::conj(v):v;
}
