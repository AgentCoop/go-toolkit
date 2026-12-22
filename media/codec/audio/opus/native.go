//go:build opus && cgo && (linux || darwin || windows)

package opus

/*
#cgo linux LDFLAGS: -l:libopus.so.0
#cgo darwin windows LDFLAGS: -lopus
#include <stdint.h>
typedef struct OpusEncoder OpusEncoder;
typedef struct OpusDecoder OpusDecoder;
extern OpusEncoder *opus_encoder_create(int32_t Fs,int channels,int application,int *error);
extern int opus_encode_float(OpusEncoder *st,const float *pcm,int frame_size,unsigned char *data,int32_t max_data_bytes);
extern int opus_encoder_ctl(OpusEncoder *st,int request,...);
extern void opus_encoder_destroy(OpusEncoder *st);
extern OpusDecoder *opus_decoder_create(int32_t Fs,int channels,int *error);
extern int opus_decode_float(OpusDecoder *st,const unsigned char *data,int32_t len,float *pcm,int frame_size,int decode_fec);
extern int opus_decoder_ctl(OpusDecoder *st,int request,...);
extern void opus_decoder_destroy(OpusDecoder *st);
extern int opus_packet_get_nb_samples(const unsigned char *packet,int32_t len,int32_t Fs);
extern const char *opus_strerror(int error);
static int setup_encoder(OpusEncoder *st, int bitrate){
 int r=opus_encoder_ctl(st,4002,bitrate); // OPUS_SET_BITRATE_REQUEST
 if(r<0)return r;
 r=opus_encoder_ctl(st,4010,5); // OPUS_SET_COMPLEXITY_REQUEST
 return r;
}
static int reset_decoder(OpusDecoder *st){return opus_decoder_ctl(st,4028);}
*/
import "C"
import (
	"fmt"
	"go-toolkit/media/codec/audio"
	"sync"
	"unsafe"
)

func Available() bool { return true }
func nativeErr(code C.int) error {
	return fmt.Errorf("opus: %s (%d)", C.GoString(C.opus_strerror(code)), int(code))
}

type encoder struct {
	mu  sync.Mutex
	ptr *C.OpusEncoder
	ch  int
}
type decoder struct {
	mu  sync.Mutex
	ptr *C.OpusDecoder
	ch  int
}

func NewEncoder(channels, bitrate int) (Encoder, error) {
	if err := validateEncoder(channels, bitrate); err != nil {
		return nil, err
	}
	var err C.int
	e := C.opus_encoder_create(audio.SampleRate, C.int(channels), 2048, &err) // OPUS_APPLICATION_VOIP
	if e == nil {
		return nil, nativeErr(err)
	}
	if err = C.setup_encoder(e, C.int(bitrate)); err < 0 {
		C.opus_encoder_destroy(e)
		return nil, nativeErr(err)
	}
	return &encoder{ptr: e, ch: channels}, nil
}
func (e *encoder) Encode(pcm []float32) ([]byte, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, audio.ErrClosed
	}
	if len(pcm)%e.ch != 0 || !validFrame(len(pcm)/e.ch) {
		return nil, audio.ErrInvalid
	}
	data := make([]byte, MaxPacket)
	n := C.opus_encode_float(e.ptr, (*C.float)(unsafe.Pointer(&pcm[0])), C.int(len(pcm)/e.ch), (*C.uchar)(unsafe.Pointer(&data[0])), C.int32_t(len(data)))
	if n < 0 {
		return nil, nativeErr(n)
	}
	return data[:int(n):int(n)], nil
}
func (e *encoder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.opus_encoder_destroy(e.ptr)
		e.ptr = nil
	}
	return nil
}

func NewDecoder(channels int) (Decoder, error) {
	if !validChannels(channels) {
		return nil, audio.ErrInvalid
	}
	var err C.int
	d := C.opus_decoder_create(audio.SampleRate, C.int(channels), &err)
	if d == nil {
		return nil, nativeErr(err)
	}
	return &decoder{ptr: d, ch: channels}, nil
}
func (d *decoder) decode(packet []byte, pcm []float32, samples int) (int, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ptr == nil {
		return 0, audio.ErrClosed
	}
	if !validDecode(samples) || len(pcm) < samples*d.ch || len(packet) > MaxPacket {
		return 0, audio.ErrInvalid
	}
	var p *C.uchar
	if len(packet) > 0 {
		p = (*C.uchar)(unsafe.Pointer(&packet[0]))
	}
	n := C.opus_decode_float(d.ptr, p, C.int32_t(len(packet)), (*C.float)(unsafe.Pointer(&pcm[0])), C.int(samples), 0)
	if n < 0 {
		return 0, nativeErr(n)
	}
	return int(n), nil
}
func (d *decoder) Decode(packet []byte, pcm []float32) (int, error) {
	if len(packet) == 0 {
		return 0, audio.ErrInvalid
	}
	n, err := PacketSamples(packet)
	if err != nil {
		return 0, err
	}
	return d.decode(packet, pcm, n)
}
func (d *decoder) Conceal(samples int, pcm []float32) (int, error) {
	return d.decode(nil, pcm, samples)
}
func (d *decoder) Reset() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ptr == nil {
		return audio.ErrClosed
	}
	if r := C.reset_decoder(d.ptr); r < 0 {
		return nativeErr(r)
	}
	return nil
}
func (d *decoder) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.ptr != nil {
		C.opus_decoder_destroy(d.ptr)
		d.ptr = nil
	}
	return nil
}
func PacketSamples(packet []byte) (int, error) {
	if len(packet) == 0 || len(packet) > MaxPacket {
		return 0, audio.ErrInvalid
	}
	n := C.opus_packet_get_nb_samples((*C.uchar)(unsafe.Pointer(&packet[0])), C.int32_t(len(packet)), audio.SampleRate)
	if n < 0 {
		return 0, nativeErr(n)
	}
	if !validDecode(int(n)) {
		return 0, audio.ErrInvalid
	}
	return int(n), nil
}
