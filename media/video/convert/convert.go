// Package convert implements deterministic CPU pixel conversion and scaling.
// YUV outputs use BT.709 limited-range coefficients and 2x2 chroma averaging.
package convert

import (
	"fmt"
	"go-toolkit/media/video/frame"
	"math"
)

func round(v float64) byte { return byte(math.Round(math.Max(0, math.Min(255, v)))) }
func rgb(p []byte, x int, f frame.PixelFormat) (float64, float64, float64) {
	i := x * 4
	if f == frame.BGRA {
		return float64(p[i+2]), float64(p[i+1]), float64(p[i])
	}
	return float64(p[i]), float64(p[i+1]), float64(p[i+2])
}
func FromRGB(src frame.Frame, format frame.PixelFormat) (frame.Frame, error) {
	if err := src.Validate(); err != nil {
		return frame.Frame{}, err
	}
	if src.Format != frame.RGBA && src.Format != frame.BGRA {
		return frame.Frame{}, fmt.Errorf("conversion: packed RGB required")
	}
	dst, err := frame.New(src.Width, src.Height, format)
	if err != nil {
		return frame.Frame{}, err
	}
	dst.PTS = src.PTS
	if format == frame.RGBA || format == frame.BGRA {
		for y := 0; y < src.Height; y++ {
			a, b := src.Row(0, y), dst.Row(0, y)
			copy(b, a)
			if format != src.Format {
				for i := 0; i < len(b); i += 4 {
					b[i], b[i+2] = b[i+2], b[i]
				}
			}
		}
		return dst, nil
	}
	if format != frame.I420 && format != frame.NV12 {
		return frame.Frame{}, frame.ErrInvalid
	}
	for y := 0; y < src.Height; y += 2 {
		a, b := src.Row(0, y), src.Row(0, y+1)
		y0, y1 := dst.Row(0, y), dst.Row(0, y+1)
		u := dst.Row(1, y/2)
		var v []byte
		if format == frame.I420 {
			v = dst.Row(2, y/2)
		}
		for x := 0; x < src.Width; x += 2 {
			var us, vs float64
			for j, row := range [][]byte{a, b} {
				for k := 0; k < 2; k++ {
					r, g, bl := rgb(row, x+k, src.Format)
					l := .2126*r + .7152*g + .0722*bl
					yy := round(16 + 219*l/255)
					if j == 0 {
						y0[x+k] = yy
					} else {
						y1[x+k] = yy
					}
					us += (bl - l) / 1.8556
					vs += (r - l) / 1.5748
				}
			}
			cb, cr := round(128+224*us/(4*255)), round(128+224*vs/(4*255))
			if format == frame.I420 {
				u[x/2], v[x/2] = cb, cr
			} else {
				u[x], u[x+1] = cb, cr
			}
		}
	}
	return dst, nil
}

// ScaleRGB bilinearly scales packed RGBA/BGRA; alpha is interpolated independently.
func ScaleRGB(src frame.Frame, w, h int) (frame.Frame, error) {
	if err := src.Validate(); err != nil {
		return frame.Frame{}, err
	}
	if src.Format != frame.RGBA && src.Format != frame.BGRA {
		return frame.Frame{}, frame.ErrInvalid
	}
	dst, err := frame.New(w, h, src.Format)
	if err != nil {
		return frame.Frame{}, err
	}
	dst.PTS = src.PTS
	for y := 0; y < h; y++ {
		fy := math.Max(0, math.Min(float64(src.Height-1), (float64(y)+.5)*float64(src.Height)/float64(h)-.5))
		y0 := int(fy)
		y1 := min(y0+1, src.Height-1)
		dy := fy - float64(y0)
		a, b, o := src.Row(0, y0), src.Row(0, y1), dst.Row(0, y)
		for x := 0; x < w; x++ {
			fx := math.Max(0, math.Min(float64(src.Width-1), (float64(x)+.5)*float64(src.Width)/float64(w)-.5))
			x0 := int(fx)
			x1 := min(x0+1, src.Width-1)
			dx := fx - float64(x0)
			for c := 0; c < 4; c++ {
				top := float64(a[x0*4+c])*(1-dx) + float64(a[x1*4+c])*dx
				bot := float64(b[x0*4+c])*(1-dx) + float64(b[x1*4+c])*dx
				o[x*4+c] = round(top*(1-dy) + bot*dy)
			}
		}
	}
	return dst, nil
}
