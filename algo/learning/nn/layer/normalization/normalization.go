// Package normalization implements normalization layers with optional affine parameters.
package normalization

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"math"
)

type Options struct {
	Epsilon  float64
	NoAffine bool
	// Features is the width of the trailing feature group. Zero normalizes the entire sample row.
	Features int
}
type Layer struct {
	o   Options
	rms bool
}

func LayerNorm(o Options) Layer { return Layer{o, false} }
func RMSNorm(o Options) Layer   { return Layer{o, true} }
func epsilon(v float64) float64 {
	if v == 0 {
		return 1e-5
	}
	return v
}
func validEpsilon(v float64) bool { return v > 0 && !math.IsInf(v, 0) }
func (o Options) width(in int) (int, error) {
	if in < 1 || o.Features < 0 {
		return 0, learning.ErrDimension
	}
	if o.Features == 0 {
		return in, nil
	}
	if in%o.Features != 0 {
		return 0, learning.ErrDimension
	}
	return o.Features, nil
}
func affine(in int, noAffine, rms bool) []parameter.Spec {
	if noAffine {
		return nil
	}
	p := []parameter.Spec{{Name: "weight", Rows: 1, Cols: in, Init: initialization.Ones}}
	if !rms {
		p = append(p, parameter.Spec{Name: "bias", Rows: 1, Cols: in, Init: initialization.Zeros})
	}
	return p
}
func (l Layer) Plan(in int) (int, []parameter.Spec, error) {
	if in < 1 {
		return 0, nil, learning.ErrDimension
	}
	if !validEpsilon(epsilon(l.o.Epsilon)) {
		return 0, nil, learning.ErrInvalidOption
	}
	w, err := l.o.width(in)
	if err != nil {
		return 0, nil, err
	}
	return in, affine(w, l.o.NoAffine, l.rms), nil
}
func applyAffine(ctx context.Context, t *ad.Tape, z ad.Tensor, p []ad.Tensor, expected []parameter.Spec) (ad.Tensor, error) {
	if len(p) != len(expected) {
		return ad.Tensor{}, learning.ErrDimension
	}
	for i, s := range expected {
		if p[i].Rows() != s.Rows || p[i].Cols() != s.Cols {
			return ad.Tensor{}, learning.ErrDimension
		}
	}
	var err error
	if len(p) > 0 {
		z, err = t.MulRow(ctx, z, p[0])
		if err != nil {
			return ad.Tensor{}, err
		}
	}
	if len(p) > 1 {
		return t.AddBias(ctx, z, p[1])
	}
	return z, nil
}
func (l Layer) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, _ bool) (ad.Tensor, error) {
	_, expected, err := l.Plan(x.Cols())
	if err != nil {
		return ad.Tensor{}, err
	}
	w, _ := l.o.width(x.Cols())
	grouped, err := t.Reshape(ctx, x, x.Rows()*(x.Cols()/w), w)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err := t.NormalizeRows(ctx, grouped, epsilon(l.o.Epsilon), l.rms)
	if err != nil {
		return ad.Tensor{}, err
	}
	z, err = applyAffine(ctx, t, z, p, expected)
	if err != nil {
		return ad.Tensor{}, err
	}
	return t.Reshape(ctx, z, x.Rows(), x.Cols())
}
