//go:build linux && cuda && vulkan && cgo

package vulkancuda

/*
#cgo pkg-config: vulkan
#cgo CFLAGS: -I/usr/local/cuda/include
#cgo LDFLAGS: -lcuda
#include <vulkan/vulkan.h>
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>

#define NBYTES 4096
#define VULKAN_WORD 0x1234abcdU
#define CUDA_WORD 0xfedc5678U
typedef struct {
 VkInstance instance;
 VkPhysicalDevice physical;
 VkDevice device;
 VkQueue queue;
 uint32_t family;
 VkBuffer external,host;
 VkDeviceMemory external_mem,host_mem;
 VkDeviceSize allocation;
 VkSemaphore ready,done;
 VkCommandPool pool;
 VkCommandBuffer commands[2];
 int memfd,readyfd,donefd;
 CUdevice cuda_device;
 CUcontext ctx;
 CUstream stream;
 char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} probe;
static void probe_close(probe *p){
 if(!p)return;
 if(p->device)vkDeviceWaitIdle(p->device);
 if(p->ctx&&p->stream){
  if(cuCtxPushCurrent(p->ctx)==CUDA_SUCCESS){
   cuStreamSynchronize(p->stream);cuStreamDestroy(p->stream);CUcontext popped;cuCtxPopCurrent(&popped);
  }
 }
 if(p->ctx)cuDevicePrimaryCtxRelease(p->cuda_device);
 if(p->memfd>=0)close(p->memfd);
 if(p->readyfd>=0)close(p->readyfd);
 if(p->donefd>=0)close(p->donefd);
 if(p->device){
  if(p->pool)vkDestroyCommandPool(p->device,p->pool,NULL);
  if(p->ready)vkDestroySemaphore(p->device,p->ready,NULL);
  if(p->done)vkDestroySemaphore(p->device,p->done,NULL);
  if(p->external)vkDestroyBuffer(p->device,p->external,NULL);
  if(p->host)vkDestroyBuffer(p->device,p->host,NULL);
  if(p->external_mem)vkFreeMemory(p->device,p->external_mem,NULL);
  if(p->host_mem)vkFreeMemory(p->device,p->host_mem,NULL);
  vkDestroyDevice(p->device,NULL);
 }
 if(p->instance)vkDestroyInstance(p->instance,NULL);
 free(p);
}
static uint32_t memory_type(probe *p,uint32_t bits,VkMemoryPropertyFlags want){
 VkPhysicalDeviceMemoryProperties props;vkGetPhysicalDeviceMemoryProperties(p->physical,&props);
 for(uint32_t i=0;i<props.memoryTypeCount;i++)if((bits&(1u<<i))&&(props.memoryTypes[i].propertyFlags&want)==want)return i;
 return UINT32_MAX;
}
static probe *probe_open(int ordinal,char *error,size_t n){
 probe *p=calloc(1,sizeof(*p));
 if(!p){snprintf(error,n,"allocate probe");return NULL;}
 p->memfd=p->readyfd=p->donefd=-1;
 #define VKCHECK(expr) do{VkResult r=(expr);if(r!=VK_SUCCESS){snprintf(error,n,"%s: %d",#expr,r);goto fail;}}while(0)
 #define CUCHECK(expr) do{CUresult r=(expr);if(r!=CUDA_SUCCESS){snprintf(error,n,"%s: %d",#expr,r);goto fail;}}while(0)
 #define REQUIRE(expr,msg) do{if(!(expr)){snprintf(error,n,"%s",msg);goto fail;}}while(0)
 CUCHECK(cuInit(0));CUCHECK(cuDeviceGet(&p->cuda_device,ordinal));
 CUuuid uuid;CUCHECK(cuDeviceGetUuid(&uuid,p->cuda_device));
 VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_1};
 VkInstanceCreateInfo inst={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
 VKCHECK(vkCreateInstance(&inst,NULL,&p->instance));
 uint32_t count=0;VKCHECK(vkEnumeratePhysicalDevices(p->instance,&count,NULL));
 REQUIRE(count>0,"no Vulkan physical devices");
 VkPhysicalDevice *physical=calloc(count,sizeof(*physical));
 REQUIRE(physical,"allocate physical devices");
 VkResult er=vkEnumeratePhysicalDevices(p->instance,&count,physical);
 if(er==VK_SUCCESS)for(uint32_t i=0;i<count;i++){
  VkPhysicalDeviceIDProperties id={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 props={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&id};
  vkGetPhysicalDeviceProperties2(physical[i],&props);
  if(!memcmp(id.deviceUUID,uuid.bytes,VK_UUID_SIZE)){p->physical=physical[i];memcpy(p->name,props.properties.deviceName,sizeof(p->name));break;}
 }
 free(physical);REQUIRE(er==VK_SUCCESS&&p->physical,"no Vulkan adapter matches CUDA UUID");
 VkPhysicalDeviceExternalBufferInfo binfo={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
 VkExternalBufferProperties bp={.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
 vkGetPhysicalDeviceExternalBufferProperties(p->physical,&binfo,&bp);
 REQUIRE(bp.externalMemoryProperties.externalMemoryFeatures&VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,"opaque FD memory not exportable");
 VkPhysicalDeviceExternalSemaphoreInfo si={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT};
 VkExternalSemaphoreProperties sp={.sType=VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
 vkGetPhysicalDeviceExternalSemaphoreProperties(p->physical,&si,&sp);
 REQUIRE(sp.externalSemaphoreFeatures&VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT,"opaque FD semaphore not exportable");
 uint32_t queues=0;vkGetPhysicalDeviceQueueFamilyProperties(p->physical,&queues,NULL);
 VkQueueFamilyProperties *qp=calloc(queues,sizeof(*qp));REQUIRE(qp,"allocate queue families");
 vkGetPhysicalDeviceQueueFamilyProperties(p->physical,&queues,qp);
 p->family=UINT32_MAX;
 for(uint32_t i=0;i<queues;i++)if(qp[i].queueCount&&(qp[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)){p->family=i;break;}
 free(qp);REQUIRE(p->family!=UINT32_MAX,"no Vulkan graphics queue");
 float priority=1.0f;
 VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=p->family,.queueCount=1,.pQueuePriorities=&priority};
 const char *extensions[]={VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
 VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi,.enabledExtensionCount=2,.ppEnabledExtensionNames=extensions};
 VKCHECK(vkCreateDevice(p->physical,&di,NULL,&p->device));
 vkGetDeviceQueue(p->device,p->family,0,&p->queue);
 VkExternalMemoryBufferCreateInfo external={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
 VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.pNext=&external,.size=NBYTES,.usage=binfo.usage,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
 VKCHECK(vkCreateBuffer(p->device,&bi,NULL,&p->external));
 VkMemoryRequirements mr;vkGetBufferMemoryRequirements(p->device,p->external,&mr);
 uint32_t type=memory_type(p,mr.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);REQUIRE(type!=UINT32_MAX,"no device local memory type");
 VkMemoryDedicatedAllocateInfo dedicated={.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,.buffer=p->external};
 VkExportMemoryAllocateInfo export={.sType=VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,.pNext=&dedicated,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
 VkMemoryAllocateInfo mi={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=&export,.allocationSize=mr.size,.memoryTypeIndex=type};
 p->allocation=mr.size;
 VKCHECK(vkAllocateMemory(p->device,&mi,NULL,&p->external_mem));
 VKCHECK(vkBindBufferMemory(p->device,p->external,p->external_mem,0));
 bi.pNext=NULL;bi.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
 VKCHECK(vkCreateBuffer(p->device,&bi,NULL,&p->host));
 vkGetBufferMemoryRequirements(p->device,p->host,&mr);
 type=memory_type(p,mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);REQUIRE(type!=UINT32_MAX,"no host coherent memory type");
 mi.pNext=NULL;mi.allocationSize=mr.size;mi.memoryTypeIndex=type;
 VKCHECK(vkAllocateMemory(p->device,&mi,NULL,&p->host_mem));VKCHECK(vkBindBufferMemory(p->device,p->host,p->host_mem,0));
 VkExportSemaphoreCreateInfo esi={.sType=VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,.handleTypes=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT};
 VkSemaphoreCreateInfo sci={.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,.pNext=&esi};
 VKCHECK(vkCreateSemaphore(p->device,&sci,NULL,&p->ready));VKCHECK(vkCreateSemaphore(p->device,&sci,NULL,&p->done));
 PFN_vkGetMemoryFdKHR getmem=(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(p->device,"vkGetMemoryFdKHR");
 PFN_vkGetSemaphoreFdKHR getsem=(PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(p->device,"vkGetSemaphoreFdKHR");
 REQUIRE(getmem&&getsem,"missing external FD exports");
 VkMemoryGetFdInfoKHR memfd={.sType=VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,.memory=p->external_mem,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
 VKCHECK(getmem(p->device,&memfd,&p->memfd));
 VkSemaphoreGetFdInfoKHR semfd={.sType=VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,.semaphore=p->ready,.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT};
 VKCHECK(getsem(p->device,&semfd,&p->readyfd));semfd.semaphore=p->done;VKCHECK(getsem(p->device,&semfd,&p->donefd));
 VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=p->family};
 VKCHECK(vkCreateCommandPool(p->device,&pi,NULL,&p->pool));
 VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=p->pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=2};
 VKCHECK(vkAllocateCommandBuffers(p->device,&ai,p->commands));
 CUCHECK(cuDevicePrimaryCtxRetain(&p->ctx,p->cuda_device));
 CUCHECK(cuCtxPushCurrent(p->ctx));
 CUresult cr=cuStreamCreate(&p->stream,CU_STREAM_NON_BLOCKING);
 CUcontext popped;CUresult pop=cuCtxPopCurrent(&popped);
 REQUIRE(cr==CUDA_SUCCESS&&pop==CUDA_SUCCESS,"create CUDA stream");
 return p;
fail:
 probe_close(p);return NULL;
}
static int probe_produce(probe *p){
 VkCommandBuffer cmd=p->commands[0];
 VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
 VkResult r=vkBeginCommandBuffer(cmd,&begin);if(r)return r;
 vkCmdFillBuffer(cmd,p->external,0,NBYTES,VULKAN_WORD);
 VkBufferMemoryBarrier release={.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,.srcQueueFamilyIndex=p->family,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL,.buffer=p->external,.size=VK_WHOLE_SIZE};
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,NULL,1,&release,0,NULL);
 r=vkEndCommandBuffer(cmd);if(r)return r;
 VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd,.signalSemaphoreCount=1,.pSignalSemaphores=&p->ready};
 return vkQueueSubmit(p->queue,1,&submit,VK_NULL_HANDLE);
}
// verify Vulkan wrote the external allocation, then overwrite it in CUDA.
static int probe_cuda(probe *p,uint64_t pointer){
 CUresult r=cuCtxPushCurrent(p->ctx);if(r)return r;
 r=cuStreamSynchronize(p->stream);
 uint32_t data[NBYTES/4];
 if(r==CUDA_SUCCESS)r=cuMemcpyDtoH(data,(CUdeviceptr)pointer,NBYTES);
 if(r==CUDA_SUCCESS)for(int i=0;i<NBYTES/4;i++)if(data[i]!=VULKAN_WORD){r=CUDA_ERROR_INVALID_VALUE;break;}
 if(r==CUDA_SUCCESS)r=cuMemsetD32Async((CUdeviceptr)pointer,CUDA_WORD,NBYTES/4,p->stream);
 CUcontext popped;CUresult pop=cuCtxPopCurrent(&popped);
 return r==CUDA_SUCCESS?pop:r;
}
static int probe_sync(probe *p){
 CUresult r=cuCtxPushCurrent(p->ctx);if(r)return r;
 r=cuStreamSynchronize(p->stream);CUcontext popped;CUresult pop=cuCtxPopCurrent(&popped);return r==CUDA_SUCCESS?pop:r;
}
static int probe_consume(probe *p){
 VkCommandBuffer cmd=p->commands[1];
 VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
 VkResult r=vkBeginCommandBuffer(cmd,&begin);if(r)return r;
 VkBufferMemoryBarrier acquire={.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT,.srcQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL,.dstQueueFamilyIndex=p->family,.buffer=p->external,.size=VK_WHOLE_SIZE};
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,1,&acquire,0,NULL);
 VkBufferCopy copy={.size=NBYTES};vkCmdCopyBuffer(cmd,p->external,p->host,1,&copy);
 VkBufferMemoryBarrier host={.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT,.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.buffer=p->host,.size=VK_WHOLE_SIZE};
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,NULL,1,&host,0,NULL);
 r=vkEndCommandBuffer(cmd);if(r)return r;
 VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
 VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.waitSemaphoreCount=1,.pWaitSemaphores=&p->done,.pWaitDstStageMask=&stage,.commandBufferCount=1,.pCommandBuffers=&cmd};
 r=vkQueueSubmit(p->queue,1,&submit,VK_NULL_HANDLE);if(r)return r;
 r=vkQueueWaitIdle(p->queue);if(r)return r;
 void *mapped=NULL;r=vkMapMemory(p->device,p->host_mem,0,NBYTES,0,&mapped);if(r)return r;
 uint32_t *data=mapped;
 for(int i=0;i<NBYTES/4;i++)if(data[i]!=CUDA_WORD){r=VK_ERROR_UNKNOWN;break;}
 vkUnmapMemory(p->device,p->host_mem);return r;
}
static uintptr_t probe_context(probe *p){return (uintptr_t)p->ctx;}
static uintptr_t probe_stream(probe *p){return (uintptr_t)p->stream;}
*/
import "C"
import (
	"errors"
	"fmt"
)

// RoundTrip allocates a dedicated exportable Vulkan buffer on the CUDA-matched
// adapter and validates both directions of sharing with two binary semaphores.
// Host readbacks are for assertion only; producer/consumer share the allocation.
func RoundTrip(ordinal int) (result RoundTripResult, err error) {
	if ordinal < 0 {
		return result, ErrInvalid
	}
	var message [512]C.char
	p := C.probe_open(C.int(ordinal), &message[0], C.size_t(len(message)))
	if p == nil {
		return result, fmt.Errorf("interop probe: %s", C.GoString(&message[0]))
	}
	defer C.probe_close(p)
	ctx, stream := uintptr(C.probe_context(p)), uintptr(C.probe_stream(p))
	b, err := ImportBuffer(ctx, int(p.memfd), uint64(p.allocation), 0, 4096, true)
	if err != nil {
		return result, err
	}
	defer func() { err = errors.Join(err, b.Close()) }()
	ready, err := ImportSemaphore(ctx, int(p.readyfd))
	if err != nil {
		return result, err
	}
	defer func() { err = errors.Join(err, ready.Close()) }()
	done, err := ImportSemaphore(ctx, int(p.donefd))
	if err != nil {
		return result, err
	}
	defer func() { err = errors.Join(err, done.Close()) }()
	if r := C.probe_produce(p); r != 0 {
		return result, fmt.Errorf("Vulkan produce: %d", r)
	}
	if err = ready.Wait(stream); err != nil {
		return result, err
	}
	if r := C.probe_cuda(p, C.uint64_t(b.Pointer())); r != 0 {
		return result, fmt.Errorf("CUDA verify/write: %d", r)
	}
	if err = done.Signal(stream); err != nil {
		return result, err
	}
	if r := C.probe_sync(p); r != 0 {
		return result, fmt.Errorf("CUDA sync: %d", r)
	}
	if r := C.probe_consume(p); r != 0 {
		return result, fmt.Errorf("Vulkan verify: %d", r)
	}
	return RoundTripResult{Adapter: C.GoString(&p.name[0]), Bytes: 4096, VulkanPattern: 0x1234abcd, CUDAPattern: 0xfedc5678}, nil
}
