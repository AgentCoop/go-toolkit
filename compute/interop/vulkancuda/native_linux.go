//go:build linux && cuda && cgo

package vulkancuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#cgo LDFLAGS: -lcuda
#include <cuda.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>

static int gt_pop(CUresult ret){
 CUcontext popped=NULL;
 CUresult pop=cuCtxPopCurrent(&popped);
 return ret==CUDA_SUCCESS?pop:ret;
}
static int gt_import(uintptr_t ctx,int fd,uint64_t allocation,uint64_t offset,uint64_t size,int dedicated,uintptr_t *out,uint64_t *ptr){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 int copy=fcntl(fd,F_DUPFD_CLOEXEC,0);
 if(copy<0){gt_pop(CUDA_SUCCESS);return -errno;}
 CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc={0};
 desc.type=CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;desc.handle.fd=copy;desc.size=allocation;desc.flags=dedicated?CUDA_EXTERNAL_MEMORY_DEDICATED:0;
 CUexternalMemory mem=NULL;
 r=cuImportExternalMemory(&mem,&desc);
 if(r!=CUDA_SUCCESS){close(copy);return gt_pop(r);}
 // CUDA owns the duplicate after a successful import.
 CUDA_EXTERNAL_MEMORY_BUFFER_DESC range={0};range.offset=offset;range.size=size;
 CUdeviceptr mapped=0;
 r=cuExternalMemoryGetMappedBuffer(&mapped,mem,&range);
 if(r!=CUDA_SUCCESS){cuDestroyExternalMemory(mem);return gt_pop(r);}
 *out=(uintptr_t)mem;*ptr=(uint64_t)mapped;
 return gt_pop(CUDA_SUCCESS);
}
static int gt_destroy_buffer(uintptr_t ctx,uintptr_t *mem,uint64_t *ptr){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 r=cuCtxSynchronize();
 if(r==CUDA_SUCCESS&&*ptr){r=cuMemFree((CUdeviceptr)*ptr);if(r==CUDA_SUCCESS)*ptr=0;}
 if(r==CUDA_SUCCESS&&*mem){r=cuDestroyExternalMemory((CUexternalMemory)*mem);if(r==CUDA_SUCCESS)*mem=0;}
 return gt_pop(r);
}
static int gt_import_semaphore(uintptr_t ctx,int fd,uintptr_t *out){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 int copy=fcntl(fd,F_DUPFD_CLOEXEC,0);
 if(copy<0){gt_pop(CUDA_SUCCESS);return -errno;}
 CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc={0};
 desc.type=CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD;desc.handle.fd=copy;
 CUexternalSemaphore sem=NULL;
 r=cuImportExternalSemaphore(&sem,&desc);
 if(r!=CUDA_SUCCESS)close(copy);else *out=(uintptr_t)sem;
 return gt_pop(r);
}
static int gt_semaphore_op(uintptr_t ctx,uintptr_t value,uintptr_t stream,int signal){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 CUexternalSemaphore sem=(CUexternalSemaphore)value;
 if(signal){
  CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS p={0};
  r=cuSignalExternalSemaphoresAsync(&sem,&p,1,(CUstream)stream);
 }else{
  CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS p={0};
  r=cuWaitExternalSemaphoresAsync(&sem,&p,1,(CUstream)stream);
 }
 return gt_pop(r);
}
static int gt_destroy_semaphore(uintptr_t ctx,uintptr_t *sem){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 r=cuCtxSynchronize();
 if(r==CUDA_SUCCESS){r=cuDestroyExternalSemaphore((CUexternalSemaphore)*sem);if(r==CUDA_SUCCESS)*sem=0;}
 return gt_pop(r);
}
static int gt_retain_primary(int ordinal,uintptr_t *out,unsigned char *uuid){
 CUdevice d;CUuuid id;CUcontext ctx;
 CUresult r=cuInit(0);if(r!=CUDA_SUCCESS)return r;
 r=cuDeviceGet(&d,ordinal);if(r!=CUDA_SUCCESS)return r;
 r=cuDeviceGetUuid(&id,d);if(r!=CUDA_SUCCESS)return r;
 r=cuDevicePrimaryCtxRetain(&ctx,d);if(r!=CUDA_SUCCESS)return r;
 for(int i=0;i<16;i++)uuid[i]=(unsigned char)id.bytes[i];
 *out=(uintptr_t)ctx;return CUDA_SUCCESS;
}
static int gt_release_primary(int ordinal){CUdevice d;CUresult r=cuDeviceGet(&d,ordinal);return r==CUDA_SUCCESS?cuDevicePrimaryCtxRelease(d):r;}
static int gt_new_stream(uintptr_t ctx,uintptr_t *out,uintptr_t *event){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 CUstream s=NULL;CUevent e=NULL;
 r=cuStreamCreate(&s,CU_STREAM_NON_BLOCKING);
 if(r==CUDA_SUCCESS)r=cuEventCreate(&e,CU_EVENT_DISABLE_TIMING);
 if(r!=CUDA_SUCCESS&&s)cuStreamDestroy(s);
 if(r==CUDA_SUCCESS){*out=(uintptr_t)s;*event=(uintptr_t)e;}
 return gt_pop(r);
}
static int gt_wait_stream(uintptr_t ctx,uintptr_t s,uintptr_t e){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 r=cuEventRecord((CUevent)e,(CUstream)s);
 if(r==CUDA_SUCCESS)r=cuEventSynchronize((CUevent)e);
 return gt_pop(r);
}
static int gt_close_stream(uintptr_t ctx,uintptr_t s,uintptr_t e){
 CUresult r=cuCtxPushCurrent((CUcontext)ctx);if(r!=CUDA_SUCCESS)return r;
 r=cuStreamSynchronize((CUstream)s);
 if(r==CUDA_SUCCESS)r=cuEventDestroy((CUevent)e);
 if(r==CUDA_SUCCESS)r=cuStreamDestroy((CUstream)s);
 return gt_pop(r);
}
static const char *gt_error(int code){const char *name=NULL;cuGetErrorString((CUresult)code,&name);return name?name:"unknown CUDA error";}
*/
import "C"
import (
	"fmt"
	"syscall"
)

func nativeErr(code C.int) error {
	if code == 0 {
		return nil
	}
	if code < 0 {
		return fmt.Errorf("duplicate external descriptor: %w", syscall.Errno(-int(code)))
	}
	return fmt.Errorf("CUDA external resource: %s (%d)", C.GoString(C.gt_error(code)), int(code))
}
func importBuffer(ctx uintptr, fd int, allocation, offset, size uint64, dedicated bool) (*Buffer, error) {
	var mem C.uintptr_t
	var p C.uint64_t
	var flag C.int
	if dedicated {
		flag = 1
	}
	err := nativeErr(C.gt_import(C.uintptr_t(ctx), C.int(fd), C.uint64_t(allocation), C.uint64_t(offset), C.uint64_t(size), flag, &mem, &p))
	if err != nil {
		return nil, err
	}
	return &Buffer{context: ctx, memory: uintptr(mem), pointer: uint64(p), size: size}, nil
}
func importSemaphore(ctx uintptr, fd int) (*Semaphore, error) {
	var sem C.uintptr_t
	if err := nativeErr(C.gt_import_semaphore(C.uintptr_t(ctx), C.int(fd), &sem)); err != nil {
		return nil, err
	}
	return &Semaphore{context: ctx, handle: uintptr(sem)}, nil
}
func destroyBuffer(b *Buffer) error {
	mem, ptr := C.uintptr_t(b.memory), C.uint64_t(b.pointer)
	err := nativeErr(C.gt_destroy_buffer(C.uintptr_t(b.context), &mem, &ptr))
	b.memory, b.pointer = uintptr(mem), uint64(ptr)
	return err
}
func destroySemaphore(s *Semaphore) error {
	handle := C.uintptr_t(s.handle)
	err := nativeErr(C.gt_destroy_semaphore(C.uintptr_t(s.context), &handle))
	s.handle = uintptr(handle)
	return err
}
func semaphoreOp(s *Semaphore, stream uintptr, signal bool) error {
	var flag C.int
	if signal {
		flag = 1
	}
	return nativeErr(C.gt_semaphore_op(C.uintptr_t(s.context), C.uintptr_t(s.handle), C.uintptr_t(stream), flag))
}

func retainPrimary(ordinal int) (*PrimaryContext, error) {
	var ctx C.uintptr_t
	var uuid [16]C.uchar
	if err := nativeErr(C.gt_retain_primary(C.int(ordinal), &ctx, &uuid[0])); err != nil {
		return nil, err
	}
	c := &PrimaryContext{handle: uintptr(ctx), ordinal: ordinal}
	for i, v := range uuid {
		c.uuid[i] = byte(v)
	}
	return c, nil
}
func releasePrimary(ordinal int) error { return nativeErr(C.gt_release_primary(C.int(ordinal))) }
func newStream(ctx uintptr) (*Stream, error) {
	var s, e C.uintptr_t
	if err := nativeErr(C.gt_new_stream(C.uintptr_t(ctx), &s, &e)); err != nil {
		return nil, err
	}
	return &Stream{context: ctx, handle: uintptr(s), event: uintptr(e)}, nil
}
func waitStream(s *Stream) error {
	return nativeErr(C.gt_wait_stream(C.uintptr_t(s.context), C.uintptr_t(s.handle), C.uintptr_t(s.event)))
}
func closeStream(s *Stream) error {
	return nativeErr(C.gt_close_stream(C.uintptr_t(s.context), C.uintptr_t(s.handle), C.uintptr_t(s.event)))
}
