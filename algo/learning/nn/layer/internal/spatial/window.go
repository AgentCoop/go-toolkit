// Package spatial computes shared NHWC window geometry for convolution and pooling.
package spatial

import (
	"go-toolkit/algo/learning"
	"math"
)

// Image is a single sample's height, width and channel layout (NHWC).
type Image struct{ Height, Width, Channels int }
type Window struct {
	Height, Width                 int
	StrideHeight, StrideWidth     int
	PadHeight, PadWidth           int
	DilationHeight, DilationWidth int
}

// Product validates positive dimensions against the index plan's int32 range.
func Product(dims ...int) (int, error) {
	n := 1
	for _, d := range dims {
		if d < 1 || d > (math.MaxInt32-1)/n {
			return 0, learning.ErrDimension
		}
		n *= d
	}
	return n, nil
}
func (i Image) Size() (int, error) { return Product(i.Height, i.Width, i.Channels) }
func norm(v int) int {
	if v == 0 {
		return 1
	}
	return v
}
func axis(input, k, stride, pad, dilation int) (int, error) {
	if input < 1 || k < 1 || stride < 1 || pad < 0 || dilation < 1 || k-1 > (math.MaxInt32-1)/dilation || pad > (math.MaxInt32-input)/2 {
		return 0, learning.ErrDimension
	}
	effective := (k-1)*dilation + 1
	if input+2*pad < effective {
		return 0, learning.ErrDimension
	}
	return (input+2*pad-effective)/stride + 1, nil
}

// Geometry normalizes unit strides/dilations and computes output extents.
func Geometry(i Image, w Window) (Image, Window, error) {
	if _, err := i.Size(); err != nil {
		return Image{}, w, err
	}
	w.StrideHeight, w.StrideWidth = norm(w.StrideHeight), norm(w.StrideWidth)
	w.DilationHeight, w.DilationWidth = norm(w.DilationHeight), norm(w.DilationWidth)
	h, err := axis(i.Height, w.Height, w.StrideHeight, w.PadHeight, w.DilationHeight)
	if err != nil {
		return Image{}, w, err
	}
	x, err := axis(i.Width, w.Width, w.StrideWidth, w.PadWidth, w.DilationWidth)
	if err != nil {
		return Image{}, w, err
	}
	o := Image{h, x, i.Channels}
	_, err = o.Size()
	return o, w, err
}

// Index computes the row-major position of one patch element, or -1 for padding.
func Index(i Image, w Window, b, oy, ox, ky, kx, c int) int32 {
	y := oy*w.StrideHeight - w.PadHeight + ky*w.DilationHeight
	x := ox*w.StrideWidth - w.PadWidth + kx*w.DilationWidth
	if y < 0 || y >= i.Height || x < 0 || x >= i.Width {
		return -1
	}
	return int32(((b*i.Height+y)*i.Width+x)*i.Channels + c)
}
