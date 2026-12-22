// Package ivf writes a simple seekable IVF container for VP8, VP9 and AV1.
package ivf

import (
	"encoding/binary"
	"fmt"
	"go-toolkit/media/codec/video"
	"io"
	"time"
)

type Writer struct {
	w      io.WriteSeeker
	cfg    video.Config
	start  int64
	count  uint32
	last   uint64
	closed bool
}

func New(w io.WriteSeeker, cfg video.Config) (*Writer, error) {
	if w == nil {
		return nil, video.ErrInvalid
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	var cc string
	switch cfg.Codec {
	case video.VP8:
		cc = "VP80"
	case video.VP9:
		cc = "VP90"
	case video.AV1:
		cc = "AV01"
	default:
		return nil, video.ErrUnsupported
	}
	start, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, err
	}
	var h [32]byte
	copy(h[:4], "DKIF")
	binary.LittleEndian.PutUint16(h[6:], 32)
	copy(h[8:12], cc)
	binary.LittleEndian.PutUint16(h[12:], uint16(cfg.Width))
	binary.LittleEndian.PutUint16(h[14:], uint16(cfg.Height))
	binary.LittleEndian.PutUint32(h[16:], uint32(cfg.FrameRate.Num))
	binary.LittleEndian.PutUint32(h[20:], uint32(cfg.FrameRate.Den))
	if err = write(w, h[:]); err != nil {
		return nil, err
	}
	return &Writer{w: w, cfg: cfg, start: start}, nil
}
func write(w io.Writer, b []byte) error {
	n, err := w.Write(b)
	if err == nil && n != len(b) {
		err = io.ErrShortWrite
	}
	return err
}
func (x *Writer) WritePacket(p video.Packet) error {
	if x.closed {
		return video.ErrClosed
	}
	if p.Codec != x.cfg.Codec || p.PTS < 0 || len(p.Data) == 0 || uint64(len(p.Data)) > uint64(^uint32(0)) || x.count == ^uint32(0) {
		return video.ErrInvalid
	}
	// Timebase is the reciprocal of nominal frame rate. Round to closest
	// tick; this also recovers integer frame indexes from nanosecond PTS.
	rate := uint64(x.cfg.FrameRate.Num)
	den := uint64(x.cfg.FrameRate.Den)
	ns := uint64(p.PTS % time.Second)
	s := uint64(p.PTS / time.Second)
	num := s * rate
	ts := num / den
	rem := num % den
	ts += (rem*uint64(time.Second) + ns*rate + den*uint64(time.Second)/2) / (den * uint64(time.Second))
	if x.count != 0 && ts <= x.last {
		return fmt.Errorf("%w: IVF timestamp order", video.ErrInvalid)
	}
	var h [12]byte
	binary.LittleEndian.PutUint32(h[:4], uint32(len(p.Data)))
	binary.LittleEndian.PutUint64(h[4:], ts)
	if err := write(x.w, h[:]); err != nil {
		return err
	}
	if err := write(x.w, p.Data); err != nil {
		return err
	}
	x.count++
	x.last = ts
	return nil
}

// Close patches the final frame count without closing the underlying file.
func (x *Writer) Close() error {
	if x.closed {
		return nil
	}
	end, err := x.w.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if _, err = x.w.Seek(x.start+24, io.SeekStart); err != nil {
		return err
	}
	var count [4]byte
	binary.LittleEndian.PutUint32(count[:], x.count)
	if err = write(x.w, count[:]); err != nil {
		return err
	}
	if _, err = x.w.Seek(end, io.SeekStart); err != nil {
		return err
	}
	x.closed = true
	return nil
}
