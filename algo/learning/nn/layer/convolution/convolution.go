// Package convolution implements differentiable shared-weight 1D and 2D
// cross-correlations using resident patch materialization and GEMM.
package convolution

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/layer/internal/spatial"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
)

type Image = spatial.Image
type Window = spatial.Window
type Options struct {
	Window               Window
	OutChannels          int
	NoBias               bool
	WeightInit, BiasInit initialization.Initializer
}

// Conv2D consumes flattened NHWC samples. Its weights are [KH*KW*Cin,Cout].
type Conv2D struct {
	input   Image
	options Options
}

func New2D(input Image, o Options) Conv2D { return Conv2D{input, o} }

// New1D uses NLC (length, channels) sample layout with a singleton height.
func New1D(length, channels, kernel, stride, padding, dilation, outChannels int, noBias bool) Conv2D {
	return New2D(Image{Height: 1, Width: length, Channels: channels}, Options{Window: Window{Height: 1, Width: kernel, StrideWidth: stride, PadWidth: padding, DilationWidth: dilation}, OutChannels: outChannels, NoBias: noBias})
}
func (c Conv2D) OutputShape() (Image, error) {
	o, _, err := spatial.Geometry(c.input, c.options.Window)
	if err != nil {
		return Image{}, err
	}
	o.Channels = c.options.OutChannels
	_, err = o.Size()
	return o, err
}
func (c Conv2D) Plan(in int) (int, []parameter.Spec, error) {
	n, err := c.input.Size()
	if err != nil || in != n {
		return 0, nil, learning.ErrDimension
	}
	o, err := c.OutputShape()
	if err != nil {
		return 0, nil, err
	}
	out, _ := o.Size()
	k, err := spatial.Product(c.options.Window.Height, c.options.Window.Width, c.input.Channels)
	if err != nil {
		return 0, nil, err
	}
	if _, err = spatial.Product(k, o.Channels); err != nil {
		return 0, nil, err
	}
	p := []parameter.Spec{{Name: "weight", Rows: k, Cols: o.Channels, Init: c.options.WeightInit}}
	if !c.options.NoBias {
		init := c.options.BiasInit
		if init == nil {
			init = initialization.Zeros
		}
		p = append(p, parameter.Spec{Name: "bias", Rows: 1, Cols: o.Channels, Init: init})
	}
	return out, p, nil
}
func (c Conv2D) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	if err := t.Validate(ctx, x); err != nil {
		return ad.Tensor{}, err
	}
	out, spec, err := c.Plan(x.Cols())
	if err != nil {
		return ad.Tensor{}, err
	}
	if len(p) != len(spec) {
		return ad.Tensor{}, learning.ErrDimension
	}
	for j, s := range spec {
		if p[j].Rows() != s.Rows || p[j].Cols() != s.Cols {
			return ad.Tensor{}, learning.ErrDimension
		}
		if err = t.Validate(ctx, p[j]); err != nil {
			return ad.Tensor{}, err
		}
	}
	o, w, _ := spatial.Geometry(c.input, c.options.Window)
	rows, err := spatial.Product(x.Rows(), o.Height, o.Width)
	if err != nil {
		return ad.Tensor{}, err
	}
	if _, err = spatial.Product(x.Rows(), out); err != nil {
		return ad.Tensor{}, err
	}
	if _, err = spatial.Product(x.Rows(), x.Cols()); err != nil {
		return ad.Tensor{}, err
	}
	count, err := spatial.Product(rows, spec[0].Rows)
	if err != nil {
		return ad.Tensor{}, err
	}
	indices := make([]int32, count)
	j := 0
	for b := 0; b < x.Rows(); b++ {
		for oy := 0; oy < o.Height; oy++ {
			for ox := 0; ox < o.Width; ox++ {
				for ky := 0; ky < w.Height; ky++ {
					for kx := 0; kx < w.Width; kx++ {
						for ch := 0; ch < c.input.Channels; ch++ {
							indices[j] = spatial.Index(c.input, w, b, oy, ox, ky, kx, ch)
							j++
						}
					}
				}
			}
		}
	}
	patches, err := t.Remap(ctx, x, rows, spec[0].Rows, indices)
	if err != nil {
		return ad.Tensor{}, err
	}
	y, err := t.MatMul(ctx, patches, p[0])
	if err != nil {
		return ad.Tensor{}, err
	}
	if !c.options.NoBias {
		y, err = t.AddBias(ctx, y, p[1])
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	return t.Reshape(ctx, y, x.Rows(), out)
}
