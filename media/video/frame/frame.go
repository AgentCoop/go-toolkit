// Package frame defines owned or explicitly borrowed CPU video frames.
package frame

import (
	"errors"
	"fmt"
	"time"
)

type PixelFormat uint8

const (
	RGBA PixelFormat = iota + 1
	BGRA
	I420
	NV12
)

var ErrInvalid = errors.New("video frame: invalid layout")

const MaxDimension = 16384
const MaxBytes = 512 << 20

type Plane struct{ Offset, Stride int }
type Frame struct {
	Width, Height int
	Format        PixelFormat
	PTS           time.Duration // monotonic presentation time relative to stream start
	Data          []byte
	Planes        [3]Plane
}
type geometry struct{ row, rows int }

func shapes(w, h int, f PixelFormat) ([]geometry, error) {
	if w <= 0 || h <= 0 || w > MaxDimension || h > MaxDimension {
		return nil, ErrInvalid
	}
	switch f {
	case RGBA, BGRA:
		return []geometry{{w * 4, h}}, nil
	case I420, NV12:
		if w%2 != 0 || h%2 != 0 {
			return nil, fmt.Errorf("%w: 4:2:0 requires even dimensions", ErrInvalid)
		}
		if f == I420 {
			return []geometry{{w, h}, {w / 2, h / 2}, {w / 2, h / 2}}, nil
		}
		return []geometry{{w, h}, {w, h / 2}}, nil
	default:
		return nil, ErrInvalid
	}
}
func New(w, h int, f PixelFormat) (Frame, error) {
	g, err := shapes(w, h, f)
	if err != nil {
		return Frame{}, err
	}
	out := Frame{Width: w, Height: h, Format: f}
	total := 0
	for i, p := range g {
		out.Planes[i] = Plane{total, p.row}
		total += p.row * p.rows
		if total > MaxBytes {
			return Frame{}, ErrInvalid
		}
	}
	out.Data = make([]byte, total)
	return out, nil
}

// WrapPacked borrows a packed RGBA/BGRA buffer; it is not copied.
func WrapPacked(w, h, stride int, f PixelFormat, data []byte, pts time.Duration) (Frame, error) {
	if f != RGBA && f != BGRA {
		return Frame{}, ErrInvalid
	}
	out := Frame{Width: w, Height: h, Format: f, PTS: pts, Data: data, Planes: [3]Plane{{Stride: stride}}}
	return out, out.Validate()
}
func (f Frame) Validate() error {
	g, err := shapes(f.Width, f.Height, f.Format)
	if err != nil {
		return err
	}
	if f.PTS < 0 || len(f.Data) > MaxBytes {
		return ErrInvalid
	}
	var ends [3]int64
	for i, p := range g {
		q := f.Planes[i]
		if q.Offset < 0 || q.Stride < p.row || q.Stride > MaxBytes {
			return ErrInvalid
		}
		end := int64(q.Offset) + int64(q.Stride)*int64(p.rows-1) + int64(p.row)
		if end > int64(len(f.Data)) || end < int64(q.Offset) {
			return ErrInvalid
		}
		ends[i] = end
		for j := 0; j < i; j++ {
			if int64(q.Offset) < ends[j] && int64(f.Planes[j].Offset) < end {
				return fmt.Errorf("%w: overlapping planes", ErrInvalid)
			}
		}
	}
	return nil
}
func (f Frame) Clone() Frame { f.Data = append([]byte(nil), f.Data...); return f }

// Row returns the active bytes of a plane row. Call Validate first.
func (f Frame) Row(plane, y int) []byte {
	g, err := shapes(f.Width, f.Height, f.Format)
	if err != nil || plane < 0 || plane >= len(g) || y < 0 || y >= g[plane].rows {
		return nil
	}
	p := f.Planes[plane]
	start := p.Offset + y*p.Stride
	return f.Data[start : start+g[plane].row]
}
