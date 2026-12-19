//go:build linux && amd64 && cgo

package cuda

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

// Stable Linux x86-64 CUDA Driver ABI subset. No toolkit headers or static
// CUDA linkage are needed for consumers. Device pointers are 64-bit values.
typedef int result;
typedef int device;
typedef struct CUctx_st *context;
typedef struct CUmod_st *module;
typedef struct CUfunc_st *function;
typedef struct CUstream_st *stream;
typedef struct CUevent_st *event;
typedef struct CUgraph_st *graph;
typedef struct CUgraphExec_st *graph_exec;
typedef unsigned long long devptr;
static void *lib;
static result (*p_Init)(unsigned int);
static result (*p_DriverGetVersion)(int*);
static result (*p_DeviceGetCount)(int*);
static result (*p_DeviceGet)(device*,int);
static result (*p_DeviceGetName)(char*,int,device);
static result (*p_DeviceTotalMem)(size_t*,device);
static result (*p_DeviceGetAttribute)(int*,int,device);
static result (*p_CtxCreate)(context*,unsigned int,device);
static result (*p_CtxDestroy)(context);
static result (*p_CtxPush)(context);
static result (*p_CtxPop)(context*);
static result (*p_CtxSync)(void);
static result (*p_MemAlloc)(devptr*,size_t);
static result (*p_MemFree)(devptr);
static result (*p_HtoD)(devptr,const void*,size_t);
static result (*p_HostAlloc)(void**,size_t,unsigned int);
static result (*p_HostFree)(void*);
static result (*p_HtoDAsync)(devptr,const void*,size_t,stream);
static result (*p_DtoHAsync)(void*,devptr,size_t,stream);
static result (*p_DtoH)(void*,devptr,size_t);
static result (*p_ModuleLoad)(module*,const void*);
static result (*p_ModuleGetFunction)(function*,module,const char*);
static result (*p_Launch)(function,unsigned int,unsigned int,unsigned int,
    unsigned int,unsigned int,unsigned int,unsigned int,stream,void**,void**);
static result (*p_StreamCreate)(stream*,unsigned int);
static result (*p_StreamSync)(stream);
static result (*p_StreamDestroy)(stream);
static result (*p_StreamWaitEvent)(stream,event,unsigned int);
static result (*p_EventCreate)(event*,unsigned int);
static result (*p_EventRecord)(event,stream);
static result (*p_EventQuery)(event);
static result (*p_EventSync)(event);
static result (*p_EventDestroy)(event);
static result (*p_ErrorName)(result,const char**);
// Optional graph API. Missing symbols do not disable ordinary CUDA kernels.
static result (*p_StreamBeginCapture)(stream,int);
static result (*p_StreamEndCapture)(stream,graph*);
static result (*p_GraphInstantiate)(graph_exec*,graph,unsigned long long);
static result (*p_GraphDestroy)(graph);
static result (*p_GraphExecDestroy)(graph_exec);
static result (*p_GraphLaunch)(graph_exec,stream);

#define LOAD(var,symbol) do { \
    *(void **)(&p_##var) = dlsym(lib, symbol); \
    if (!p_##var) { dlclose(lib); lib=NULL; return symbol; } \
} while(0)
static const char* load_driver(void) {
    lib = dlopen("libcuda.so.1", RTLD_NOW|RTLD_LOCAL);
    if (!lib) return dlerror();
    LOAD(Init,"cuInit");
    LOAD(DriverGetVersion,"cuDriverGetVersion");
    LOAD(DeviceGetCount,"cuDeviceGetCount");
    LOAD(DeviceGet,"cuDeviceGet");
    LOAD(DeviceGetName,"cuDeviceGetName");
    LOAD(DeviceTotalMem,"cuDeviceTotalMem_v2");
    LOAD(DeviceGetAttribute,"cuDeviceGetAttribute");
    LOAD(CtxCreate,"cuCtxCreate_v2");
    LOAD(CtxDestroy,"cuCtxDestroy_v2");
    LOAD(CtxPush,"cuCtxPushCurrent_v2");
    LOAD(CtxPop,"cuCtxPopCurrent_v2");
    LOAD(CtxSync,"cuCtxSynchronize");
    LOAD(MemAlloc,"cuMemAlloc_v2");
    LOAD(MemFree,"cuMemFree_v2");
    LOAD(HtoD,"cuMemcpyHtoD_v2");
    LOAD(HostAlloc,"cuMemHostAlloc");
    LOAD(HostFree,"cuMemFreeHost");
    LOAD(HtoDAsync,"cuMemcpyHtoDAsync_v2");
    LOAD(DtoHAsync,"cuMemcpyDtoHAsync_v2");
    LOAD(DtoH,"cuMemcpyDtoH_v2");
    LOAD(ModuleLoad,"cuModuleLoadData");
    LOAD(ModuleGetFunction,"cuModuleGetFunction");
    LOAD(Launch,"cuLaunchKernel");
    LOAD(StreamCreate,"cuStreamCreate");
    LOAD(StreamSync,"cuStreamSynchronize");
    LOAD(StreamDestroy,"cuStreamDestroy_v2");
    LOAD(StreamWaitEvent,"cuStreamWaitEvent");
    LOAD(EventCreate,"cuEventCreate");
    LOAD(EventRecord,"cuEventRecord");
    LOAD(EventQuery,"cuEventQuery");
    LOAD(EventSync,"cuEventSynchronize");
    LOAD(EventDestroy,"cuEventDestroy_v2");
    LOAD(ErrorName,"cuGetErrorName");
    *(void **)(&p_StreamBeginCapture)=dlsym(lib,"cuStreamBeginCapture_v2");
    *(void **)(&p_StreamEndCapture)=dlsym(lib,"cuStreamEndCapture");
    *(void **)(&p_GraphInstantiate)=dlsym(lib,"cuGraphInstantiateWithFlags");
    *(void **)(&p_GraphDestroy)=dlsym(lib,"cuGraphDestroy");
    *(void **)(&p_GraphExecDestroy)=dlsym(lib,"cuGraphExecDestroy");
    *(void **)(&p_GraphLaunch)=dlsym(lib,"cuGraphLaunch");
    return NULL;
}
static result driver_init(void) { return p_Init(0); }
static result driver_version(int *version) { return p_DriverGetVersion(version); }
static const char* error_name(result r) {
    const char *name=NULL;
    if (p_ErrorName(r,&name)!=0 || !name) return "CUDA_ERROR";
    return name;
}
static result device_count(int *n) { return p_DeviceGetCount(n); }
static result device_info(int ordinal,char *name,size_t *size,int *major,int *minor) {
    device d; result r=p_DeviceGet(&d,ordinal); if(r) return r;
    r=p_DeviceGetName(name,256,d); if(r) return r;
    r=p_DeviceTotalMem(size,d); if(r) return r;
    r=p_DeviceGetAttribute(major,75,d); if(r) return r;
    return p_DeviceGetAttribute(minor,76,d);
}
static result context_create(int ordinal,uintptr_t *out) {
    device d; context h,popped; result r=p_DeviceGet(&d,ordinal); if(r) return r;
    r=p_CtxCreate(&h,0,d); if(r) return r;
    r=p_CtxPop(&popped);
    if(r) { p_CtxDestroy(h); return r; }
    *out=(uintptr_t)h; return 0;
}
static result context_destroy(uintptr_t ctx) { return p_CtxDestroy((context)ctx); }
// Every context-bound operation pushes and pops within one cgo call, so
// Go goroutine migration cannot leave a context attached to another thread.
static result finish(result r) {
    context popped;
    result pop = p_CtxPop(&popped);
    return r ? r : pop;
}
static result alloc_buffer(uintptr_t ctx,size_t size,uint64_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    devptr ptr;
    r=p_MemAlloc(&ptr,size);
    if(!r) *out=(uint64_t)ptr;
    return finish(r);
}
static result free_buffer(uintptr_t ctx,uint64_t ptr) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    // Drain all streams before releasing storage referenced by queued kernels.
    r=p_CtxSync(); if(r) return finish(r);
    return finish(p_MemFree(ptr));
}
static result write_buffer(uintptr_t ctx,uint64_t ptr,const void *src,size_t size) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    r=p_HtoD(ptr,src,size);
    if(!r) r=p_CtxSync();
    return finish(r);
}
static result read_buffer(uintptr_t ctx,uint64_t ptr,void *dst,size_t size) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    r=p_DtoH(dst,ptr,size);
    return finish(r);
}
static result load_module(uintptr_t ctx,const void *image,uintptr_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    module m;
    r=p_ModuleLoad(&m,image);
    if(!r) *out=(uintptr_t)m;
    return finish(r);
}
static result get_function(uintptr_t ctx, uintptr_t mod,const char *name,uintptr_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    function kernel;
    r=p_ModuleGetFunction(&kernel,(module)mod,name);
    if(!r) *out=(uintptr_t)kernel;
    return finish(r);
}
static result launch_vector(uintptr_t ctx, uintptr_t fn,
    int64_t n,uint64_t y,int64_t ys,uint64_t x,int64_t xs,double alpha,double beta,uint64_t aux,int64_t cols,int64_t rs,int64_t cs,int64_t inner,int64_t br,int64_t bc,uint64_t offsets,uint64_t indices,uint64_t flags,int f32,uintptr_t queue) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    float alpha32=(float)alpha, beta32=(float)beta;
    devptr yp=(devptr)y, xp=(devptr)x;
    devptr ap=(devptr)aux, op=(devptr)offsets, ip=(devptr)indices;
    // The driver consumes the parameter count in the entry's metadata.
    // Legacy entries use the original 16 parameters; Extended BLAS entries add flags.
    void *args[]={&n,&yp,&ys,&xp,&xs,f32?(void*)&alpha32:(void*)&alpha,f32?(void*)&beta32:(void*)&beta,&ap,&cols,&rs,&cs,&inner,&br,&bc,&op,&ip,&flags};
    unsigned int threads=256;
    int64_t blocks=1+(n-1)/threads;
    if(blocks>65535) blocks=65535;
    r=p_Launch((function)fn,(unsigned int)blocks,1,1,threads,1,1,0,(stream)queue,args,NULL);
    if(!r && !queue) r=p_CtxSync();
    return finish(r);
}

typedef struct {
    int64_t n; uint64_t y; int64_t ys,count;
    uint64_t x[8]; int64_t strides[8]; double re[8],im[8]; uint64_t valid;
} combination_params;
static result launch_combination(uintptr_t ctx, uintptr_t fn, combination_params *p, uintptr_t queue) {
    result r=p_CtxPush((context)ctx);if(r)return r;
    void *args[]={p};
    int64_t blocks=1+(p->n-1)/256;if(blocks>65535)blocks=65535;
    r=p_Launch((function)fn,(unsigned int)blocks,1,1,256,1,1,0,(stream)queue,args,NULL);
    if(!r&&!queue)r=p_CtxSync();
    return finish(r);
}

static result launch_reduction(uintptr_t ctx, uintptr_t fn,
    int64_t n,uint64_t x,int64_t xs,uint64_t y,int64_t ys,uint64_t out,double scale,
    unsigned int blocks,uintptr_t queue) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    devptr xp=(devptr)x, yp=(devptr)y, dst=(devptr)out;
    void *args[]={&n,&xp,&xs,&yp,&ys,&dst,&scale};
    r=p_Launch((function)fn,blocks,1,1,256,1,1,0,(stream)queue,args,NULL);
    if(!r && !queue) r=p_CtxSync();
    return finish(r);
}

// A capture is performed in one cgo call on one OS thread. Kernel function
// handles and module lifetimes are resolved by Go before starting capture.
typedef struct {
    uintptr_t fn;
    int64_t n,ys,xs;
    uint64_t y,x;
    double alpha;
    int f32;
} vector_graph_node;

static int graph_supported(void) {
    return p_StreamBeginCapture && p_StreamEndCapture && p_GraphInstantiate &&
        p_GraphDestroy && p_GraphExecDestroy && p_GraphLaunch;
}
static result graph_build(uintptr_t ctx,uintptr_t queue,const vector_graph_node *nodes,size_t count,uintptr_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    r=p_StreamBeginCapture((stream)queue,1); // THREAD_LOCAL
    if(r) return finish(r);
    for(size_t i=0;i<count && !r;i++) {
        const vector_graph_node *node=&nodes[i];
        int64_t n=node->n,ys=node->ys,xs=node->xs,zero_i=0;
        devptr yp=(devptr)node->y,xp=(devptr)node->x,zero_p=0;
        double alpha=node->alpha,beta=0;
        float alpha32=(float)alpha,beta32=0;
        void *args[]={&n,&yp,&ys,&xp,&xs,node->f32?(void*)&alpha32:(void*)&alpha,node->f32?(void*)&beta32:(void*)&beta,&zero_p,&zero_i,&zero_i,&zero_i,&zero_i,&zero_i,&zero_i,&zero_p,&zero_p};
        int64_t blocks=1+(n-1)/256; if(blocks>65535) blocks=65535;
        r=p_Launch((function)node->fn,(unsigned int)blocks,1,1,256,1,1,0,(stream)queue,args,NULL);
    }
    graph captured=NULL;
    result end=p_StreamEndCapture((stream)queue,&captured);
    if(!r) r=end;
    graph_exec executable=NULL;
    if(!r) r=p_GraphInstantiate(&executable,captured,0);
    if(captured) {
        result cleanup=p_GraphDestroy(captured);
        if(!r && cleanup) { if(executable) p_GraphExecDestroy(executable); executable=NULL; r=cleanup; }
    }
    if(!r) *out=(uintptr_t)executable;
    return finish(r);
}
static result graph_launch(uintptr_t ctx,uintptr_t executable,uintptr_t queue) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_GraphLaunch((graph_exec)executable,(stream)queue));
}
static result graph_destroy(uintptr_t ctx,uintptr_t executable) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_GraphExecDestroy((graph_exec)executable));
}

static result stream_create(uintptr_t ctx,uintptr_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    stream q; r=p_StreamCreate(&q,1); // CU_STREAM_NON_BLOCKING
    if(!r) *out=(uintptr_t)q;
    return finish(r);
}
static result context_sync(uintptr_t ctx) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_CtxSync());
}
static result stream_sync(uintptr_t ctx,uintptr_t q) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_StreamSync((stream)q));
}
static result stream_destroy(uintptr_t ctx,uintptr_t q) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_StreamDestroy((stream)q));
}
static result event_record(uintptr_t ctx,uintptr_t q,uintptr_t *out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    event e; r=p_EventCreate(&e,3); // BLOCKING_SYNC | DISABLE_TIMING
    if(r) return finish(r);
    r=p_EventRecord(e,(stream)q);
    if(r) p_EventDestroy(e); else *out=(uintptr_t)e;
    return finish(r);
}
static result event_query(uintptr_t ctx,uintptr_t e) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_EventQuery((event)e));
}
static result event_sync(uintptr_t ctx,uintptr_t e) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_EventSync((event)e));
}
static result event_destroy(uintptr_t ctx,uintptr_t e) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_EventDestroy((event)e));
}
static result stream_wait(uintptr_t ctx,uintptr_t q,uintptr_t e) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_StreamWaitEvent((stream)q,(event)e,0));
}
static result pinned_alloc(uintptr_t ctx,size_t size,void **out) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    r=p_HostAlloc(out,size,0);
    return finish(r);
}
static result pinned_free(uintptr_t ctx,void *ptr) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    return finish(p_HostFree(ptr));
}
static result pinned_free_after_context(void *ptr) { return p_HostFree(ptr); }
static result stream_copy(uintptr_t ctx,uintptr_t q,uint64_t ptr,void *host,size_t size,int upload) {
    result r=p_CtxPush((context)ctx); if(r) return r;
    r=upload?p_HtoDAsync(ptr,host,size,(stream)q):p_DtoHAsync(host,ptr,size,(stream)q);
    return finish(r);
}
*/
import "C"

import (
	"fmt"
	"go-toolkit/compute/backend"
	"sync"
	"unsafe"
)

type nativeDriver struct{}

var initialize sync.Once
var initializeErr error

func platformDriver() driverAPI { return nativeDriver{} }
func status(op string, n C.result) error {
	if n == 0 {
		return nil
	}
	return &DriverError{Operation: op, Code: int(n), Name: C.GoString(C.error_name(n))}
}
func (nativeDriver) init() error {
	initialize.Do(func() {
		if msg := C.load_driver(); msg != nil {
			initializeErr = fmt.Errorf("loading NVIDIA libcuda.so.1: %s", C.GoString(msg))
			return
		}
		initializeErr = status("cuInit", C.driver_init())
	})
	return initializeErr
}
func (nativeDriver) count() (int, error) {
	var count C.int
	err := status("cuDeviceGetCount", C.device_count(&count))
	return int(count), err
}
func (nativeDriver) info(ordinal int) (gpuInfo, error) {
	var name [256]C.char
	var size C.size_t
	var major, minor C.int
	err := status("CUDA device information", C.device_info(C.int(ordinal), &name[0], &size, &major, &minor))
	name[255] = 0
	if err != nil {
		return gpuInfo{}, err
	}
	var version C.int
	if err := status("cuDriverGetVersion", C.driver_version(&version)); err != nil {
		return gpuInfo{}, err
	}
	return gpuInfo{name: C.GoString(&name[0]), capacity: uint64(size), major: int(major), minor: int(minor), driverAPIVersion: int(version)}, nil
}
func (nativeDriver) create(ordinal int) (uintptr, error) {
	var h C.uintptr_t
	err := status("cuCtxCreate", C.context_create(C.int(ordinal), &h))
	return uintptr(h), err
}
func (nativeDriver) destroy(ctx uintptr) error {
	return status("cuCtxDestroy", C.context_destroy(C.uintptr_t(ctx)))
}
func (nativeDriver) alloc(ctx uintptr, size int) (uint64, error) {
	var ptr C.uint64_t
	err := status("cuMemAlloc", C.alloc_buffer(C.uintptr_t(ctx), C.size_t(size), &ptr))
	return uint64(ptr), err
}
func (nativeDriver) free(ctx uintptr, ptr uint64) error {
	return status("cuMemFree", C.free_buffer(C.uintptr_t(ctx), C.uint64_t(ptr)))
}
func (nativeDriver) read(ctx uintptr, ptr uint64, dst []byte) error {
	return status("cuMemcpyDtoH", C.read_buffer(C.uintptr_t(ctx), C.uint64_t(ptr), unsafe.Pointer(unsafe.SliceData(dst)), C.size_t(len(dst))))
}
func (nativeDriver) write(ctx uintptr, ptr uint64, src []byte) error {
	return status("cuMemcpyHtoD", C.write_buffer(C.uintptr_t(ctx), C.uint64_t(ptr), unsafe.Pointer(unsafe.SliceData(src)), C.size_t(len(src))))
}
func (nativeDriver) module(ctx uintptr, image []byte) (uintptr, error) {
	var mod C.uintptr_t
	err := status("cuModuleLoadData", C.load_module(C.uintptr_t(ctx), unsafe.Pointer(unsafe.SliceData(image)), &mod))
	return uintptr(mod), err
}
func (nativeDriver) function(ctx, mod uintptr, name string) (uintptr, error) {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))
	var fn C.uintptr_t
	err := status("cuModuleGetFunction "+name, C.get_function(C.uintptr_t(ctx), C.uintptr_t(mod), s, &fn))
	return uintptr(fn), err
}

func (d nativeDriver) launch(ctx, mod uintptr, name string, args launchArgs) error {
	fn, err := d.function(ctx, mod, name)
	if err != nil {
		return err
	}
	return d.launchFunction(ctx, fn, name, args)
}
func (nativeDriver) launchFunction(ctx, fn uintptr, name string, args launchArgs) error {
	var f32 C.int
	if args.f32 {
		f32 = 1
	}
	return status("cuLaunchKernel "+name, C.launch_vector(C.uintptr_t(ctx), C.uintptr_t(fn), C.int64_t(args.n), C.uint64_t(args.y), C.int64_t(args.ys), C.uint64_t(args.x), C.int64_t(args.xs), C.double(args.alpha), C.double(args.beta), C.uint64_t(args.aux), C.int64_t(args.cols), C.int64_t(args.rs), C.int64_t(args.cs), C.int64_t(args.inner), C.int64_t(args.br), C.int64_t(args.bc), C.uint64_t(args.offsets), C.uint64_t(args.indices), C.uint64_t(args.flags), f32, C.uintptr_t(args.stream)))
}

func (d nativeDriver) reduce(ctx, mod uintptr, name string, args reductionArgs) error {
	fn, err := d.function(ctx, mod, name)
	if err != nil {
		return err
	}
	return d.reduceFunction(ctx, fn, name, args)
}
func (nativeDriver) reduceFunction(ctx, fn uintptr, name string, args reductionArgs) error {
	return status("cuLaunchKernel "+name, C.launch_reduction(C.uintptr_t(ctx), C.uintptr_t(fn),
		C.int64_t(args.n), C.uint64_t(args.x), C.int64_t(args.xs), C.uint64_t(args.y), C.int64_t(args.ys), C.uint64_t(args.out), C.double(args.scale), C.uint(args.blocks), C.uintptr_t(args.stream)))
}

func (nativeDriver) createStream(ctx uintptr) (uintptr, error) {
	var q C.uintptr_t
	err := status("cuStreamCreate", C.stream_create(C.uintptr_t(ctx), &q))
	return uintptr(q), err
}
func (nativeDriver) syncStream(ctx, q uintptr) error {
	return status("cuStreamSynchronize", C.stream_sync(C.uintptr_t(ctx), C.uintptr_t(q)))
}
func (nativeDriver) destroyStream(ctx, q uintptr) error {
	return status("cuStreamDestroy", C.stream_destroy(C.uintptr_t(ctx), C.uintptr_t(q)))
}
func (nativeDriver) recordEvent(ctx, q uintptr) (uintptr, error) {
	var e C.uintptr_t
	err := status("cuEventRecord", C.event_record(C.uintptr_t(ctx), C.uintptr_t(q), &e))
	return uintptr(e), err
}
func (nativeDriver) queryEvent(ctx, e uintptr) (bool, error) {
	n := C.event_query(C.uintptr_t(ctx), C.uintptr_t(e))
	if n == 600 {
		return false, nil
	} // CUDA_ERROR_NOT_READY
	return n == 0, status("cuEventQuery", n)
}
func (nativeDriver) syncEvent(ctx, e uintptr) error {
	return status("cuEventSynchronize", C.event_sync(C.uintptr_t(ctx), C.uintptr_t(e)))
}
func (nativeDriver) destroyEvent(ctx, e uintptr) error {
	return status("cuEventDestroy", C.event_destroy(C.uintptr_t(ctx), C.uintptr_t(e)))
}
func (nativeDriver) waitEvent(ctx, q, e uintptr) error {
	return status("cuStreamWaitEvent", C.stream_wait(C.uintptr_t(ctx), C.uintptr_t(q), C.uintptr_t(e)))
}

func (nativeDriver) allocPinned(ctx uintptr, size int) ([]byte, error) {
	var p unsafe.Pointer
	if err := status("cuMemHostAlloc", C.pinned_alloc(C.uintptr_t(ctx), C.size_t(size), &p)); err != nil {
		return nil, err
	}
	return unsafe.Slice((*byte)(p), size), nil
}
func (nativeDriver) freePinned(ctx uintptr, b []byte) error {
	return status("cuMemFreeHost", C.pinned_free(C.uintptr_t(ctx), unsafe.Pointer(unsafe.SliceData(b))))
}
func (nativeDriver) copyAsync(ctx, q uintptr, ptr uint64, b []byte, upload bool) error {
	var write C.int
	if upload {
		write = 1
	}
	return status("cuMemcpyAsync", C.stream_copy(C.uintptr_t(ctx), C.uintptr_t(q), C.uint64_t(ptr), unsafe.Pointer(unsafe.SliceData(b)), C.size_t(len(b)), write))
}

func (nativeDriver) syncContext(ctx uintptr) error {
	return status("cuCtxSynchronize", C.context_sync(C.uintptr_t(ctx)))
}
func (nativeDriver) freePinnedAfterContext(b []byte) error {
	return status("cuMemFreeHost after context destruction", C.pinned_free_after_context(unsafe.Pointer(unsafe.SliceData(b))))
}

func (nativeDriver) buildGraph(ctx, queue uintptr, nodes []graphNode) (uintptr, error) {
	if C.graph_supported() == 0 {
		return 0, backend.ErrUnsupportedCapability
	}
	cnodes := make([]C.vector_graph_node, len(nodes))
	for i, n := range nodes {
		cnodes[i].fn = C.uintptr_t(n.function)
		cnodes[i].n = C.int64_t(n.args.n)
		cnodes[i].ys = C.int64_t(n.args.ys)
		cnodes[i].xs = C.int64_t(n.args.xs)
		cnodes[i].y = C.uint64_t(n.args.y)
		cnodes[i].x = C.uint64_t(n.args.x)
		cnodes[i].alpha = C.double(n.args.alpha)
		if n.args.f32 {
			cnodes[i].f32 = 1
		}
	}
	var out C.uintptr_t
	err := status("CUDA graph capture/instantiate", C.graph_build(C.uintptr_t(ctx), C.uintptr_t(queue), (*C.vector_graph_node)(unsafe.Pointer(unsafe.SliceData(cnodes))), C.size_t(len(cnodes)), &out))
	return uintptr(out), err
}
func (nativeDriver) launchGraph(ctx, g, q uintptr) error {
	return status("cuGraphLaunch", C.graph_launch(C.uintptr_t(ctx), C.uintptr_t(g), C.uintptr_t(q)))
}
func (nativeDriver) destroyGraph(ctx, g uintptr) error {
	return status("cuGraphExecDestroy", C.graph_destroy(C.uintptr_t(ctx), C.uintptr_t(g)))
}

func (nativeDriver) launchCombinationFunction(ctx, fn uintptr, name string, args combinationArgs) error {
	p := C.combination_params{n: C.int64_t(args.n), y: C.uint64_t(args.y), ys: C.int64_t(args.ys), count: C.int64_t(args.count), valid: C.uint64_t(args.valid)}
	for i := range args.x {
		p.x[i] = C.uint64_t(args.x[i])
		p.strides[i] = C.int64_t(args.strides[i])
		p.re[i] = C.double(args.re[i])
		p.im[i] = C.double(args.im[i])
	}
	return status("cuLaunchKernel "+name, C.launch_combination(C.uintptr_t(ctx), C.uintptr_t(fn), &p, C.uintptr_t(args.stream)))
}
