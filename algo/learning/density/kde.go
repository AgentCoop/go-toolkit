// Package density implements continuous probability density estimation.
package density

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
)

// KDEOptions requires a finite, positive isotropic Gaussian bandwidth in
// feature units. Fit does not standardize features or choose a bandwidth.
type KDEOptions struct{ Bandwidth float64 }

type KDE struct {
	x                  dense.Matrix[float64]
	bandwidth, logNorm float64
}

// FitKDE stores observations for exact Gaussian kernel density estimation.
func FitKDE(ctx context.Context, x dense.Matrix[float64], o KDEOptions) (*KDE, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if !check.Finite(o.Bandwidth) || o.Bandwidth <= 0 {
		return nil, learning.ErrInvalidOption
	}
	norm := -math.Log(float64(x.Rows())) - float64(x.Cols())*(math.Log(o.Bandwidth)+0.5*math.Log(2*math.Pi))
	if !check.Finite(norm) {
		return nil, learning.ErrNonFinite
	}
	return &KDE{x.Clone(), o.Bandwidth, norm}, nil
}

// ScoreSamples returns the natural log of the density at each query row.
// Exact evaluation costs O(n*d) per row; the model does not mutate queries.
func (m *KDE) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	logs := make([]float64, m.x.Rows())
	for i := range out {
		for j := range logs {
			logs[j] = -0.5 * mathx.ScaledSquaredDistance(x.Row(i), m.x.Row(j), m.bandwidth)
		}
		lse, err := mathx.NormalizeLogs(logs)
		if err != nil {
			return nil, err
		}
		out[i] = lse + m.logNorm
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}

// Density exponentiates log densities. Underflow to zero is permitted.
func (m *KDE) Density(x dense.Matrix[float64]) ([]float64, error) {
	out, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	for i, v := range out {
		out[i] = math.Exp(v)
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
