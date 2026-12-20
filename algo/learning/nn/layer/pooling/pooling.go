// Package pooling implements differentiable spatial pooling over NHWC samples.
package pooling

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/layer/internal/spatial"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
)

type Image = spatial.Image
type Window = spatial.Window
type Kind uint8

const (
	Max Kind = iota
	Average
)

type Pool2D struct {
	input  Image
	window Window
	kind   Kind
}

func New2D(input Image, window Window, kind Kind) Pool2D { return Pool2D{input, window, kind} }
func New1D(length, channels, kernel, stride int, kind Kind) Pool2D {
	return New2D(Image{Height: 1, Width: length, Channels: channels}, Window{Height: 1, Width: kernel, StrideWidth: stride}, kind)
}
func (p Pool2D) OutputShape() (Image, error) {
	if p.kind > Average {
		return Image{}, learning.ErrInvalidOption
	}
	// Zero padding contributes to average's denominator. Max currently accepts
	// valid windows only; a synthetic zero would change negative maxima.
	if p.kind == Max && (p.window.PadHeight != 0 || p.window.PadWidth != 0) {
		return Image{}, learning.ErrInvalidOption
	}
	o, _, err := spatial.Geometry(p.input, p.window)
	return o, err
}
func (p Pool2D) Plan(in int) (int, []parameter.Spec, error) {
	n, err := p.input.Size()
	if err != nil || n != in {
		return 0, nil, learning.ErrDimension
	}
	o, err := p.OutputShape()
	if err != nil {
		return 0, nil, err
	}
	n, err = o.Size()
	return n, nil, err
}
func (p Pool2D) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, params []ad.Tensor, _ bool) (ad.Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	if len(params) != 0 {
		return ad.Tensor{}, learning.ErrDimension
	}
	out, _, err := p.Plan(x.Cols())
	if err != nil {
		return ad.Tensor{}, err
	}
	o, w, _ := spatial.Geometry(p.input, p.window)
	rows, err := spatial.Product(x.Rows(), out)
	if err != nil {
		return ad.Tensor{}, err
	}
	if _, err = spatial.Product(x.Rows(), x.Cols()); err != nil {
		return ad.Tensor{}, err
	}
	k, err := spatial.Product(w.Height, w.Width)
	if err != nil {
		return ad.Tensor{}, err
	}
	n, err := spatial.Product(rows, k)
	if err != nil {
		return ad.Tensor{}, err
	}
	m := make([]int32, n)
	j := 0
	for b := 0; b < x.Rows(); b++ {
		for oy := 0; oy < o.Height; oy++ {
			for ox := 0; ox < o.Width; ox++ {
				for ch := 0; ch < o.Channels; ch++ {
					for ky := 0; ky < w.Height; ky++ {
						for kx := 0; kx < w.Width; kx++ {
							m[j] = spatial.Index(p.input, w, b, oy, ox, ky, kx, ch)
							j++
						}
					}
				}
			}
		}
	}
	z, err := t.Remap(ctx, x, rows, k, m)
	if err != nil {
		return ad.Tensor{}, err
	}
	if p.kind == Max {
		z, err = t.MaxRows(ctx, z)
	} else {
		z, err = t.MeanCols(ctx, z)
	}
	if err != nil {
		return ad.Tensor{}, err
	}
	return t.Reshape(ctx, z, x.Rows(), out)
}
