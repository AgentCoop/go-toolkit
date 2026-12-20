// Package bayes implements multiclass Naive Bayes classifiers.
package bayes

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/ds/matrix/dense"
)

type kind uint8

const (
	gaussian kind = iota
	multinomial
	bernoulli
)

// GaussianOptions specifies an absolute population variance floor. Zero
// selects 1e-9, useful for constant features and single-observation classes.
type GaussianOptions struct{ VarianceFloor float64 }

// CountOptions specifies positive additive smoothing. Zero selects 1
// (Laplace smoothing). Priors are empirical class frequencies.
type CountOptions struct{ Alpha float64 }

// Classifier stores fitted log priors and feature distributions. It owns
// its parameters and can be used concurrently for prediction.
type Classifier struct {
	kind          kind
	features      int
	classes       []int
	prior         []float64
	first, second dense.Matrix[float64]
}

func (m *Classifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}

func initialize(ctx context.Context, x dense.Matrix[float64], labels []int, k kind) (*Classifier, []int, []int, error) {
	if err := check.Context(ctx); err != nil {
		return nil, nil, nil, err
	}
	classes, encoded, err := check.Classes(x, labels)
	if err != nil {
		return nil, nil, nil, err
	}
	n := make([]int, len(classes))
	for _, c := range encoded {
		n[c]++
	}
	prior := make([]float64, len(n))
	for c, count := range n {
		prior[c] = math.Log(float64(count) / float64(x.Rows()))
	}
	a, err := dense.Zeros[float64](len(n), x.Cols())
	if err != nil {
		return nil, nil, nil, learning.ErrDimension
	}
	b, err := dense.Zeros[float64](len(n), x.Cols())
	if err != nil {
		return nil, nil, nil, learning.ErrDimension
	}
	return &Classifier{k, x.Cols(), classes, prior, a, b}, encoded, n, nil
}

// FitGaussian estimates a mean and population variance per class/feature
// using Welford's updates. Features may be any finite real-valued data.
func FitGaussian(ctx context.Context, x dense.Matrix[float64], labels []int, opts GaussianOptions) (*Classifier, error) {
	floor := opts.VarianceFloor
	if floor == 0 {
		floor = 1e-9
	}
	if !check.Finite(floor) || floor <= 0 {
		return nil, learning.ErrInvalidOption
	}
	m, encoded, n, err := initialize(ctx, x, labels, gaussian)
	if err != nil {
		return nil, err
	}
	seen := make([]int, len(n))
	for i, c := range encoded {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		seen[c]++
		for j, v := range x.Row(i) {
			mean, varsum := m.first.Row(c), m.second.Row(c)
			delta := v - mean[j]
			mean[j] += delta / float64(seen[c])
			varsum[j] += delta * (v - mean[j])
		}
	}
	for c, count := range n {
		for j, v := range m.second.Row(c) {
			m.second.Set(c, j, max(floor, v/float64(count)))
		}
	}
	if err := check.Values(m.first.Data()); err != nil {
		return nil, err
	}
	if err := check.Values(m.second.Data()); err != nil {
		return nil, err
	}
	return m, nil
}

// FitMultinomial models nonnegative feature counts (fractional counts are
// accepted). A completely zero class uses the smoothed uniform distribution.
func FitMultinomial(ctx context.Context, x dense.Matrix[float64], labels []int, opts CountOptions) (*Classifier, error) {
	return fitCounts(ctx, x, labels, opts, multinomial)
}

// FitBernoulli models binary features, requiring each value to be 0 or 1.
// Absence of a feature contributes to the log likelihood.
func FitBernoulli(ctx context.Context, x dense.Matrix[float64], labels []int, opts CountOptions) (*Classifier, error) {
	return fitCounts(ctx, x, labels, opts, bernoulli)
}

func fitCounts(ctx context.Context, x dense.Matrix[float64], labels []int, opts CountOptions, k kind) (*Classifier, error) {
	alpha := opts.Alpha
	if alpha == 0 {
		alpha = 1
	}
	if !check.Finite(alpha) || alpha <= 0 {
		return nil, learning.ErrInvalidOption
	}
	m, encoded, n, err := initialize(ctx, x, labels, k)
	if err != nil {
		return nil, err
	}
	for i, c := range encoded {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j, v := range x.Row(i) {
			if v < 0 || k == bernoulli && v != 0 && v != 1 {
				return nil, learning.ErrInvalidOption
			}
			m.first.Row(c)[j] += v
		}
	}
	for c, count := range n {
		var denom float64
		if k == multinomial {
			denom = alpha * float64(x.Cols())
			for _, v := range m.first.Row(c) {
				denom += v
			}
		} else {
			denom = float64(count) + 2*alpha
		}
		if !check.Finite(denom) || denom <= 0 {
			return nil, learning.ErrNonFinite
		}
		logD := math.Log(denom)
		for j, v := range m.first.Row(c) {
			m.first.Set(c, j, math.Log(v+alpha)-logD)
			if k == bernoulli {
				m.second.Set(c, j, math.Log(float64(count)-v+alpha)-logD)
			}
		}
	}
	if err := check.Values(m.first.Data()); err != nil {
		return nil, err
	}
	if err := check.Values(m.second.Data()); err != nil {
		return nil, err
	}
	return m, nil
}

// PredictProba returns probabilities in sorted Classes order. Log-space
// accumulation and log-sum-exp normalization avoid likelihood underflow.
func (m *Classifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || m.features == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		row := x.Row(i)
		for _, v := range row {
			if m.kind != gaussian && (v < 0 || m.kind == bernoulli && v != 0 && v != 1) {
				return dense.Matrix[float64]{}, learning.ErrInvalidOption
			}
		}
		for c := range m.classes {
			logp := m.prior[c]
			for j, v := range row {
				a, b := m.first.At(c, j), m.second.At(c, j)
				switch m.kind {
				case gaussian:
					sd := math.Sqrt(b)
					d := v - a
					if math.IsInf(d, 0) {
						d = v/sd - a/sd
					} else {
						d /= sd
					}
					logp -= 0.5 * (math.Log(2*math.Pi) + math.Log(b) + d*d)
				case multinomial:
					logp += v * a
				case bernoulli:
					if v == 1 {
						logp += a
					} else {
						logp += b
					}
				}
			}
			out.Set(i, c, logp)
		}
		if _, err := mathx.NormalizeLogs(out.Row(i)); err != nil {
			return dense.Matrix[float64]{}, err
		}
	}
	return out, nil
}

// Predict returns the most probable class; exact ties select the smallest label.
func (m *Classifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	probs, err := m.PredictProba(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = m.classes[mathx.Argmax(probs.Row(i))]
	}
	return out, nil
}
