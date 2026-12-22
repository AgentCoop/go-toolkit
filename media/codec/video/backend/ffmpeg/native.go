//go:build ffmpeg && cgo

package ffmpeg

/*
#cgo pkg-config: libavcodec libavutil libswscale
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/hwcontext.h>
#include <stdint.h>
#cgo cuda CFLAGS: -DGT_CUDA -I/usr/local/cuda/include
#cgo cuda LDFLAGS: -lcuda
#ifdef GT_CUDA
#include <libavutil/hwcontext_cuda.h>
#endif
#include <libavutil/opt.h>
#include <libavutil/mathematics.h>
#include <libswscale/swscale.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdatomic.h>

typedef struct {
 AVCodecContext *ctx;
 AVFrame *frame;
 AVPacket *packet;
 struct SwsContext *sws;
 enum AVPixelFormat srcfmt;
 uint8_t *scratch; size_t scratch_capacity;
 int cuda;
} gt_encoder;
static int gt_again(void){return AVERROR(EAGAIN);}
static int gt_eof(void){return AVERROR_EOF;}
static int gt_invalid(void){return AVERROR(EINVAL);}
static void gt_release(gt_encoder *e){
 if(!e)return;
 sws_freeContext(e->sws);
 free(e->scratch);
 av_packet_free(&e->packet);
 av_frame_free(&e->frame);
 avcodec_free_context(&e->ctx);
 free(e);
}
static enum AVPixelFormat gt_format(int f){
 switch(f){case 1:return AV_PIX_FMT_RGBA;case 2:return AV_PIX_FMT_BGRA;case 3:return AV_PIX_FMT_YUV420P;case 4:return AV_PIX_FMT_NV12;default:return AV_PIX_FMT_NONE;}
}
static int gt_available(const char *name){return avcodec_find_encoder_by_name(name)!=NULL;}
static gt_encoder *gt_open(const char *name,const char *codec_name,int w,int h,int fn,int fd,int fmt,int64_t bitrate,int64_t maxrate,int gop,const char *cuda_device,int *err){
 *err=AVERROR(EINVAL);
 const AVCodec *codec=avcodec_find_encoder_by_name(name);
 if(!codec){*err=AVERROR_ENCODER_NOT_FOUND;return NULL;}
 if(strcmp(avcodec_get_name(codec->id),codec_name)!=0)return NULL;
 gt_encoder *e=calloc(1,sizeof(*e));
 if(!e){*err=AVERROR(ENOMEM);return NULL;}
 e->srcfmt=gt_format(fmt);
 e->ctx=avcodec_alloc_context3(codec);e->frame=av_frame_alloc();e->packet=av_packet_alloc();
 if(!e->ctx||!e->frame||!e->packet){*err=AVERROR(ENOMEM);goto fail;}
 AVCodecContext *c=e->ctx;
 c->width=w;c->height=h;c->time_base=(AVRational){1,90000};c->framerate=(AVRational){fn,fd};
 c->pix_fmt=strstr(name,"_nvenc")?AV_PIX_FMT_NV12:AV_PIX_FMT_YUV420P;
 c->bit_rate=bitrate;c->rc_max_rate=maxrate;
 if(maxrate>0)c->rc_buffer_size=(int)(maxrate*fd/fn*2);
 c->gop_size=gop;c->max_b_frames=0;c->thread_count=1;c->flags|=AV_CODEC_FLAG_LOW_DELAY;
 c->color_range=AVCOL_RANGE_MPEG;c->colorspace=AVCOL_SPC_BT709;c->color_primaries=AVCOL_PRI_BT709;c->color_trc=AVCOL_TRC_BT709;
 if(cuda_device){
#ifndef GT_CUDA
  *err=AVERROR(ENOSYS);goto fail;
#else
  if(!strstr(name,"_nvenc")||fmt!=4){*err=AVERROR(EINVAL);goto fail;}
  AVBufferRef *dev=NULL;
  AVDictionary *device_opts=NULL;
  av_dict_set(&device_opts,"primary_ctx","1",0);
  *err=av_hwdevice_ctx_create(&dev,AV_HWDEVICE_TYPE_CUDA,cuda_device,device_opts,0);
  av_dict_free(&device_opts);
  if(*err<0)goto fail;
  c->hw_frames_ctx=av_hwframe_ctx_alloc(dev);
  av_buffer_unref(&dev);
  if(!c->hw_frames_ctx){*err=AVERROR(ENOMEM);goto fail;}
  AVHWFramesContext *frames=(AVHWFramesContext*)c->hw_frames_ctx->data;
  frames->format=AV_PIX_FMT_CUDA;frames->sw_format=AV_PIX_FMT_NV12;
  frames->width=w;frames->height=h;
  *err=av_hwframe_ctx_init(c->hw_frames_ctx);
  if(*err<0)goto fail;
  c->pix_fmt=AV_PIX_FMT_CUDA;
  e->cuda=1;
#endif
 }
 AVDictionary *opts=NULL;
 if(!strcmp(name,"libx264")){
  av_dict_set(&opts,"preset","ultrafast",0);av_dict_set(&opts,"tune","zerolatency",0);
  av_dict_set(&opts,"profile","baseline",0);
  av_dict_set(&opts,"x264-params","repeat-headers=1:annexb=1:scenecut=0",0);
 }else if(!strcmp(name,"libx265")){
  av_dict_set(&opts,"preset","ultrafast",0);av_dict_set(&opts,"tune","zerolatency",0);
  av_dict_set(&opts,"x265-params","repeat-headers=1:pools=1:frame-threads=1:log-level=error:min-keyint=1:open-gop=0:scenecut=0",0);
  av_dict_set(&opts,"forced-idr","1",0);
 }else if(strstr(name,"_nvenc")){
  av_dict_set(&opts,"preset","p4",0);av_dict_set(&opts,"tune","ull",0);
  av_dict_set(&opts,"zerolatency","1",0);av_dict_set(&opts,"forced-idr","1",0);av_dict_set(&opts,"delay","0",0);
  if(!strcmp(name,"h264_nvenc"))av_dict_set(&opts,"profile","baseline",0);
 }else if(!strncmp(name,"libvpx",6)){
  av_dict_set(&opts,"deadline","realtime",0);av_dict_set(&opts,"cpu-used","8",0);av_dict_set(&opts,"lag-in-frames","0",0);
 }else if(!strcmp(name,"libaom-av1")){
  av_dict_set(&opts,"usage","realtime",0);av_dict_set(&opts,"cpu-used","8",0);av_dict_set(&opts,"lag-in-frames","0",0);
 }
 *err=avcodec_open2(c,codec,&opts);
 if(*err>=0 && av_dict_count(opts)>0)*err=AVERROR_OPTION_NOT_FOUND;
 av_dict_free(&opts);
 if(*err<0)goto fail;
 if(e->cuda)return e;
 e->frame->format=c->pix_fmt;e->frame->width=w;e->frame->height=h;
 e->frame->color_range=c->color_range;e->frame->colorspace=c->colorspace;e->frame->color_primaries=c->color_primaries;e->frame->color_trc=c->color_trc;
 *err=av_frame_get_buffer(e->frame,32);if(*err<0)goto fail;
 e->sws=sws_getContext(w,h,e->srcfmt,w,h,c->pix_fmt,SWS_BILINEAR,NULL,NULL,NULL);
 if(!e->sws){*err=AVERROR(EINVAL);goto fail;}
 const int *coeff=sws_getCoefficients(SWS_CS_ITU709);
 *err=sws_setColorspaceDetails(e->sws,coeff,fmt==1||fmt==2,coeff,0,0,1<<16,1<<16);
 if(*err<0)goto fail;
 return e;
fail:
 gt_release(e);return NULL;
}
static int64_t gt_timestamp(int64_t ns){return av_rescale_q(ns,(AVRational){1,1000000000},(AVRational){1,90000});}
static int64_t gt_ns(int64_t ts){return av_rescale_q(ts,(AVRational){1,90000},(AVRational){1,1000000000});}
static int gt_encode(gt_encoder *e,const uint8_t *input,size_t length,int o0,int o1,int o2,int s0,int s1,int s2,int64_t pts,int key){
 int ret=av_frame_make_writable(e->frame);if(ret<0)return ret;
 if(e->srcfmt==e->ctx->pix_fmt && e->srcfmt==AV_PIX_FMT_NV12){
  // Exact-size plane copies: no libswscale and no intermediate host scratch.
  const uint8_t *src[2]={input+o0,input+o1};int strides[2]={s0,s1};
  for(int plane=0;plane<2;plane++){
   int rows=plane?e->ctx->height/2:e->ctx->height;
   for(int y=0;y<rows;y++)memcpy(e->frame->data[plane]+y*e->frame->linesize[plane],src[plane]+y*strides[plane],e->ctx->width);
  }
 }else{
  // FFmpeg SIMD scaling may read padding, so copy to C-owned padded scratch.
  if(length+64>e->scratch_capacity){uint8_t *mem=realloc(e->scratch,length+64);if(!mem)return AVERROR(ENOMEM);e->scratch=mem;e->scratch_capacity=length+64;}
  memcpy(e->scratch,input,length);memset(e->scratch+length,0,64);const uint8_t *base=e->scratch;
  const uint8_t *src[4]={base+o0,NULL,NULL,NULL};int strides[4]={s0,s1,s2,0};
  if(e->srcfmt==AV_PIX_FMT_NV12||e->srcfmt==AV_PIX_FMT_YUV420P)src[1]=base+o1;
  if(e->srcfmt==AV_PIX_FMT_YUV420P)src[2]=base+o2;
  ret=sws_scale(e->sws,src,strides,0,e->ctx->height,e->frame->data,e->frame->linesize);
  if(ret!=e->ctx->height)return ret<0?ret:AVERROR(EINVAL);
 }
 e->frame->pts=pts;
 e->frame->pict_type=key?AV_PICTURE_TYPE_I:AV_PICTURE_TYPE_NONE;
 return avcodec_send_frame(e->ctx,e->frame);
}
static int gt_cuda_supported(void){
#ifdef GT_CUDA
 return 1;
#else
 return 0;
#endif
}
static uintptr_t gt_cuda_context(gt_encoder *e){
#ifdef GT_CUDA
 AVHWFramesContext *frames=(AVHWFramesContext*)e->ctx->hw_frames_ctx->data;
 AVCUDADeviceContext *dev=(AVCUDADeviceContext*)frames->device_ctx->hwctx;
 return (uintptr_t)dev->cuda_ctx;
#else
 return 0;
#endif
}
static int gt_cuda_acquire(gt_encoder *e){
 if(!e->cuda)return AVERROR(ENOSYS);
 av_frame_unref(e->frame);
 return av_hwframe_get_buffer(e->ctx->hw_frames_ctx,e->frame,0);
}
static uint64_t gt_cuda_ptr(gt_encoder *e,int plane){return (uint64_t)(uintptr_t)e->frame->data[plane];}
static int gt_cuda_pitch(gt_encoder *e,int plane){return e->frame->linesize[plane];}
static void gt_cuda_discard(gt_encoder *e){av_frame_unref(e->frame);}
static int gt_cuda_sync(gt_encoder *e){
#ifdef GT_CUDA
 CUcontext ctx=(CUcontext)gt_cuda_context(e),previous;
 CUresult r=cuCtxPushCurrent(ctx);
 if(r!=CUDA_SUCCESS)return AVERROR_EXTERNAL;
 r=cuCtxSynchronize();
 CUresult pop=cuCtxPopCurrent(&previous);
 return r==CUDA_SUCCESS&&pop==CUDA_SUCCESS?0:AVERROR_EXTERNAL;
#else
 return AVERROR(ENOSYS);
#endif
}
static int gt_cuda_encode(gt_encoder *e,int64_t pts,int key){
 if(!e->cuda)return AVERROR(ENOSYS);
 int ret=gt_cuda_sync(e);if(ret<0)return ret;
 e->frame->pts=pts;
 e->frame->color_range=e->ctx->color_range;e->frame->colorspace=e->ctx->colorspace;e->frame->color_primaries=e->ctx->color_primaries;e->frame->color_trc=e->ctx->color_trc;
 e->frame->pict_type=key?AV_PICTURE_TYPE_I:AV_PICTURE_TYPE_NONE;
 ret=avcodec_send_frame(e->ctx,e->frame);
 if(ret>=0)av_frame_unref(e->frame);
 return ret;
}
// Test fixture uses only device-side memset, never an uploaded CPU frame.
static int gt_cuda_fill(gt_encoder *e,int y,int uv){
#ifdef GT_CUDA
 CUcontext ctx=(CUcontext)gt_cuda_context(e),previous;
 CUresult r=cuCtxPushCurrent(ctx);
 if(r!=CUDA_SUCCESS)return AVERROR_EXTERNAL;
 r=cuMemsetD2D8((CUdeviceptr)(uintptr_t)e->frame->data[0],e->frame->linesize[0],(unsigned char)y,e->ctx->width,e->ctx->height);
 if(r==CUDA_SUCCESS)r=cuMemsetD2D8((CUdeviceptr)(uintptr_t)e->frame->data[1],e->frame->linesize[1],(unsigned char)uv,e->ctx->width,e->ctx->height/2);
 CUresult pop=cuCtxPopCurrent(&previous);
 return r==CUDA_SUCCESS&&pop==CUDA_SUCCESS?0:AVERROR_EXTERNAL;
#else
 return AVERROR(ENOSYS);
#endif
}
typedef struct {atomic_int refs;atomic_int done;} gt_completion;
static void gt_completion_release(gt_completion *t){
 if(t&&atomic_fetch_sub_explicit(&t->refs,1,memory_order_acq_rel)==1)free(t);
}
static void gt_external_release(void *opaque,uint8_t *data){
 (void)data;gt_completion *t=opaque;
 atomic_store_explicit(&t->done,1,memory_order_release);
 gt_completion_release(t);
}
static int gt_completion_ready(gt_completion *t){return t&&atomic_load_explicit(&t->done,memory_order_acquire);}
static int gt_cuda_pitch_alignment(gt_encoder *e,int *pitch){
#ifdef GT_CUDA
 CUcontext ctx=(CUcontext)gt_cuda_context(e),previous;
 CUresult r=cuCtxPushCurrent(ctx);if(r!=CUDA_SUCCESS)return AVERROR_EXTERNAL;
 CUdevice d;int alignment=0;
 r=cuCtxGetDevice(&d);
 if(r==CUDA_SUCCESS)r=cuDeviceGetAttribute(&alignment,CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT,d);
 CUresult pop=cuCtxPopCurrent(&previous);
 if(r!=CUDA_SUCCESS||pop!=CUDA_SUCCESS||alignment<=0)return AVERROR_EXTERNAL;
 *pitch=((e->ctx->width+alignment-1)/alignment)*alignment;return 0;
#else
 return AVERROR(ENOSYS);
#endif
}
static int gt_external_encode(gt_encoder *e,uint64_t ptr,int pitch,size_t size,int64_t pts,int key,gt_completion **out){
#ifndef GT_CUDA
 return AVERROR(ENOSYS);
#else
 if(!e->cuda||!ptr||pitch<e->ctx->width)return AVERROR(EINVAL);
 AVFrame *f=av_frame_alloc();if(!f)return AVERROR(ENOMEM);
 gt_completion *t=calloc(1,sizeof(*t));
 if(!t){av_frame_free(&f);return AVERROR(ENOMEM);}
 atomic_init(&t->refs,2);atomic_init(&t->done,0);
 f->buf[0]=av_buffer_create((uint8_t*)(uintptr_t)ptr,size,gt_external_release,t,0);
 if(!f->buf[0]){free(t);av_frame_free(&f);return AVERROR(ENOMEM);}
 f->hw_frames_ctx=av_buffer_ref(e->ctx->hw_frames_ctx);
 if(!f->hw_frames_ctx){av_frame_free(&f);gt_completion_release(t);return AVERROR(ENOMEM);}
 f->format=AV_PIX_FMT_CUDA;f->width=e->ctx->width;f->height=e->ctx->height;
 f->data[0]=(uint8_t*)(uintptr_t)ptr;f->data[1]=f->data[0]+(size_t)pitch*f->height;
 f->linesize[0]=pitch;f->linesize[1]=pitch;f->pts=pts;
 f->color_range=e->ctx->color_range;f->colorspace=e->ctx->colorspace;f->color_primaries=e->ctx->color_primaries;f->color_trc=e->ctx->color_trc;
 f->pict_type=key?AV_PICTURE_TYPE_I:AV_PICTURE_TYPE_NONE;
 int r=avcodec_send_frame(e->ctx,f);
 av_frame_free(&f);
 if(r<0){gt_completion_release(t);return r;}
 *out=t;return 0;
#endif
}
static int gt_flush(gt_encoder *e){return avcodec_send_frame(e->ctx,NULL);}
static int gt_receive(gt_encoder *e){av_packet_unref(e->packet);return avcodec_receive_packet(e->ctx,e->packet);}
static int gt_key(gt_encoder *e){return (e->packet->flags&AV_PKT_FLAG_KEY)!=0;}
static int64_t gt_pts(gt_encoder *e){return gt_ns(e->packet->pts);}
static int64_t gt_dts(gt_encoder *e){return gt_ns(e->packet->dts==AV_NOPTS_VALUE?e->packet->pts:e->packet->dts);}
static int64_t gt_duration(gt_encoder *e){return gt_ns(e->packet->duration);}
static uint8_t *gt_data(gt_encoder *e){return e->packet->data;}
static int gt_size(gt_encoder *e){return e->packet->size;}
static int gt_error(char *buf,int n,int code){return av_strerror(code,buf,n);}
*/
import "C"
import (
	"context"
	"fmt"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/video/frame"
	"io"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

type encoder struct {
	c                     *C.gt_encoder
	cfg                   video.Config
	flushed, havePTS, key bool
	lastPTS               C.int64_t
	cuda                  bool
	surface               CUDASurface
}

func Available(name string) bool {
	if name == "" || strings.ContainsRune(name, 0) {
		return false
	}
	n := C.CString(name)
	defer C.free(unsafe.Pointer(n))
	return C.gt_available(n) != 0
}
func avErr(code C.int) error {
	if code >= 0 {
		return nil
	}
	if code == C.gt_again() {
		return video.ErrAgain
	}
	if code == C.gt_eof() {
		return io.EOF
	}
	var msg [256]C.char
	C.gt_error(&msg[0], 256, code)
	return fmt.Errorf("ffmpeg: %s (%d)", C.GoString(&msg[0]), int(code))
}
func Open(cfg video.Config, o Options) (video.Encoder, error) {
	e, err := open(cfg, o, nil)
	if err != nil {
		return nil, err
	}
	return e, nil
}
func open(cfg video.Config, o Options, dev *C.char) (*encoder, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	name := o.Encoder
	if name == "" {
		name = SoftwareName(cfg.Codec)
	}
	if !Available(name) {
		return nil, unavailable(name)
	}
	cn, cc := C.CString(name), C.CString(string(cfg.Codec))
	defer C.free(unsafe.Pointer(cn))
	defer C.free(unsafe.Pointer(cc))
	var code C.int
	ptr := C.gt_open(cn, cc, C.int(cfg.Width), C.int(cfg.Height), C.int(cfg.FrameRate.Num), C.int(cfg.FrameRate.Den), C.int(cfg.PixelFormat), C.int64_t(cfg.Bitrate), C.int64_t(cfg.MaxBitrate), C.int(cfg.GOPSize), dev, &code)
	if ptr == nil {
		return nil, fmt.Errorf("open %s: %w", name, avErr(code))
	}
	return &encoder{c: ptr, cfg: cfg, key: true, cuda: dev != nil}, nil
}
func (e *encoder) check(ctx context.Context) error {
	if e.c == nil {
		return video.ErrClosed
	}
	return ctx.Err()
}
func (e *encoder) Encode(ctx context.Context, f frame.Frame) error {
	if err := e.check(ctx); err != nil {
		return err
	}
	if e.flushed {
		return io.EOF
	}
	if e.cuda {
		return video.ErrUnsupported
	}
	if err := f.Validate(); err != nil {
		return err
	}
	if f.Width != e.cfg.Width || f.Height != e.cfg.Height || f.Format != e.cfg.PixelFormat {
		return video.ErrInvalid
	}
	pts := C.gt_timestamp(C.int64_t(f.PTS))
	if e.havePTS && pts <= e.lastPTS {
		return fmt.Errorf("%w: nonmonotonic PTS", video.ErrInvalid)
	}
	p := f.Planes
	key := C.int(0)
	if e.key {
		key = 1
	}
	// Copy into reusable C-owned padded scratch inside the synchronous C call.
	code := C.gt_encode(e.c, (*C.uint8_t)(unsafe.Pointer(&f.Data[0])), C.size_t(len(f.Data)), C.int(p[0].Offset), C.int(p[1].Offset), C.int(p[2].Offset), C.int(p[0].Stride), C.int(p[1].Stride), C.int(p[2].Stride), pts, key)
	if err := avErr(code); err != nil {
		return err
	}
	e.lastPTS = pts
	e.havePTS = true
	e.key = false
	return nil
}
func (e *encoder) Receive(ctx context.Context) (video.Packet, error) {
	if err := e.check(ctx); err != nil {
		return video.Packet{}, err
	}
	if err := avErr(C.gt_receive(e.c)); err != nil {
		return video.Packet{}, err
	}
	d := time.Duration(C.gt_duration(e.c))
	if d <= 0 {
		d = e.cfg.FrameDuration()
	}
	return video.Packet{Codec: e.cfg.Codec, Data: C.GoBytes(unsafe.Pointer(C.gt_data(e.c)), C.gt_size(e.c)), PTS: time.Duration(C.gt_pts(e.c)), DTS: time.Duration(C.gt_dts(e.c)), Duration: d, Keyframe: C.gt_key(e.c) != 0}, nil
}
func (e *encoder) RequestKeyframe() error {
	if e.c == nil {
		return video.ErrClosed
	}
	if e.flushed {
		return io.EOF
	}
	e.key = true
	return nil
}
func (e *encoder) Flush(ctx context.Context) error {
	if err := e.check(ctx); err != nil {
		return err
	}
	if e.flushed {
		return nil
	}
	if e.surface.Lease != 0 {
		return video.ErrInvalid
	}
	if err := avErr(C.gt_flush(e.c)); err != nil {
		return err
	}
	e.flushed = true
	return nil
}
func (e *encoder) Reconfigure(ctx context.Context, c video.Config) error {
	if err := e.check(ctx); err != nil {
		return err
	}
	if err := c.Validate(); err != nil {
		return err
	}
	if c == e.cfg {
		return nil
	}
	return video.ErrUnsupported
}
func (e *encoder) Close() error {
	if e.c != nil {
		if e.surface.Lease != 0 {
			_ = C.gt_cuda_sync(e.c)
		}
		C.gt_release(e.c)
		e.c = nil
		e.surface = CUDASurface{}
	}
	return nil
}

var cudaLease atomic.Uint64

// OpenCUDA opens a native NVENC encoder with an FFmpeg CUDA hardware-frame
// pool. Build with ffmpeg,cuda and the CUDA SDK headers/driver. The device
// argument is a CUDA ordinal (e.g. "0"). No host frame or software scaler is
// used by AcquireCUDA/EncodeCUDA.
func OpenCUDA(cfg video.Config, o Options, device string) (CUDAEncoder, error) {
	if C.gt_cuda_supported() == 0 {
		return nil, unavailable("CUDA surfaces: build with -tags 'ffmpeg cuda'")
	}
	if cfg.PixelFormat != frame.NV12 || !strings.HasSuffix(o.Encoder, "_nvenc") || device == "" || strings.ContainsRune(device, 0) {
		return nil, video.ErrInvalid
	}
	dev := C.CString(device)
	defer C.free(unsafe.Pointer(dev))
	e, err := open(cfg, o, dev)
	if err != nil {
		return nil, err
	}
	return e, nil
}
func (e *encoder) AcquireCUDA(ctx context.Context) (CUDASurface, error) {
	if err := e.check(ctx); err != nil {
		return CUDASurface{}, err
	}
	if !e.cuda {
		return CUDASurface{}, video.ErrUnsupported
	}
	if e.flushed {
		return CUDASurface{}, io.EOF
	}
	if e.surface.Lease != 0 {
		return CUDASurface{}, video.ErrAgain
	}
	if err := avErr(C.gt_cuda_acquire(e.c)); err != nil {
		return CUDASurface{}, err
	}
	e.surface = CUDASurface{Lease: cudaLease.Add(1), Context: uintptr(C.gt_cuda_context(e.c)), Y: uint64(C.gt_cuda_ptr(e.c, 0)), UV: uint64(C.gt_cuda_ptr(e.c, 1)), YPitch: int(C.gt_cuda_pitch(e.c, 0)), UVPitch: int(C.gt_cuda_pitch(e.c, 1)), Width: e.cfg.Width, Height: e.cfg.Height}
	if e.surface.Y == 0 || e.surface.UV == 0 || e.surface.YPitch < e.cfg.Width || e.surface.UVPitch < e.cfg.Width || e.surface.Context == 0 {
		C.gt_cuda_discard(e.c)
		e.surface = CUDASurface{}
		return CUDASurface{}, video.ErrInvalid
	}
	return e.surface, nil
}
func (e *encoder) EncodeCUDA(ctx context.Context, s CUDASurface, t time.Duration) error {
	if err := e.check(ctx); err != nil {
		return err
	}
	if e.flushed {
		return io.EOF
	}
	if s.Lease == 0 || s != e.surface || t < 0 {
		return video.ErrInvalid
	}
	pts := C.gt_timestamp(C.int64_t(t))
	if e.havePTS && pts <= e.lastPTS {
		return video.ErrInvalid
	}
	key := C.int(0)
	if e.key {
		key = 1
	}
	if err := avErr(C.gt_cuda_encode(e.c, pts, key)); err != nil {
		return err
	}
	e.surface = CUDASurface{}
	e.lastPTS = pts
	e.havePTS = true
	e.key = false
	return nil
}
func (e *encoder) DiscardCUDA(s CUDASurface) error {
	if e.c == nil {
		return video.ErrClosed
	}
	if s.Lease == 0 || s != e.surface {
		return video.ErrInvalid
	}
	if err := avErr(C.gt_cuda_sync(e.c)); err != nil {
		return err
	}
	C.gt_cuda_discard(e.c)
	e.surface = CUDASurface{}
	return nil
}
func (e *encoder) fillCUDA(s CUDASurface, y, uv byte) error {
	if s.Lease == 0 || s != e.surface {
		return video.ErrInvalid
	}
	return avErr(C.gt_cuda_fill(e.c, C.int(y), C.int(uv)))
}

type completion struct {
	mu    sync.Mutex
	token *C.gt_completion
}

func (c *completion) Ready() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.token != nil && C.gt_completion_ready(c.token) != 0
}
func (c *completion) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.token != nil {
		C.gt_completion_release(c.token)
		c.token = nil
	}
	return nil
}

func (e *encoder) ExternalLayout() (uintptr, int, error) {
	if e.c == nil {
		return 0, 0, video.ErrClosed
	}
	if !e.cuda {
		return 0, 0, video.ErrUnsupported
	}
	var pitch C.int
	if err := avErr(C.gt_cuda_pitch_alignment(e.c, &pitch)); err != nil {
		return 0, 0, err
	}
	return uintptr(C.gt_cuda_context(e.c)), int(pitch), nil
}
func (e *encoder) EncodeExternalCUDA(ctx context.Context, f ExternalCUDAFrame, t time.Duration) (Completion, error) {
	if err := e.check(ctx); err != nil {
		return nil, err
	}
	if e.flushed {
		return nil, io.EOF
	}
	nativeCtx, pitch, err := e.ExternalLayout()
	if err != nil {
		return nil, err
	}
	if e.surface.Lease != 0 || t < 0 || f.Context != nativeCtx || f.Pointer == 0 || f.Pitch != pitch || f.Width != e.cfg.Width || f.Height != e.cfg.Height || f.Size < uint64(pitch)*uint64(f.Height+f.Height/2) {
		return nil, video.ErrInvalid
	}
	pts := C.gt_timestamp(C.int64_t(t))
	if e.havePTS && pts <= e.lastPTS {
		return nil, video.ErrInvalid
	}
	key := C.int(0)
	if e.key {
		key = 1
	}
	var token *C.gt_completion
	code := C.gt_external_encode(e.c, C.uint64_t(f.Pointer), C.int(f.Pitch), C.size_t(f.Size), pts, key, &token)
	if err = avErr(code); err != nil {
		return nil, err
	}
	e.havePTS = true
	e.lastPTS = pts
	e.key = false
	return &completion{token: token}, nil
}
