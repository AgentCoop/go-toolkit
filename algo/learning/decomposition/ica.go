package decomposition

import (
	"context"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/compute"
	"go-toolkit/ds/matrix/dense"
)

// ICAOptions configures deflationary FastICA with tanh contrast. Components
// defaults to min(n-1,p). RankTolerance is relative to the largest variance.
type ICAOptions struct {
	Components, MaxIterations int
	Tolerance, RankTolerance  float64
	Seed                      int64
}
type ICAStats struct {
	Iterations []int
	Converged  bool
}
type ICA struct {
	mean             []float64
	unmixing, mixing dense.Matrix[float64]
	stats            ICAStats
}

func (m *ICA) Mean() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.mean)
}
func (m *ICA) Components() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.unmixing.Clone()
}
func (m *ICA) Mixing() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.mixing.Clone()
}
func (m *ICA) Stats() ICAStats {
	if m == nil {
		return ICAStats{}
	}
	return ICAStats{slices.Clone(m.stats.Iterations), m.stats.Converged}
}
func icaDot(a, b []float64) float64 {
	v := 0.
	for j, x := range a {
		v = math.FMA(x, b[j], v)
	}
	return v
}
func icaNormalize(w []float64, prior dense.Matrix[float64], k int) bool {
	for pass := 0; pass < 2; pass++ {
		for j := 0; j < k; j++ {
			p := prior.Row(j)
			dot := icaDot(w, p)
			for i, v := range p {
				w[i] -= dot * v
			}
		}
	}
	n := 0.
	for _, v := range w {
		n = math.Hypot(n, v)
	}
	if !check.Finite(n) || n < 1e-14 {
		return false
	}
	for i := range w {
		w[i] /= n
	}
	return true
}

// FitICA uses compute-backed PCA whitening and native fixed-point extraction.
// Recovered components have arbitrary order and unit population variance,
// with deterministic signs (largest unmixing coefficient positive).
func FitICA(ctx context.Context, e *compute.Execution, x dense.Matrix[float64], o ICAOptions) (*ICA, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	n, p := x.Rows(), x.Cols()
	if n < 2 {
		return nil, learning.ErrDimension
	}
	if o.Components == 0 {
		o.Components = min(n-1, p)
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 500
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.RankTolerance == 0 {
		o.RankTolerance = 1e-12
	}
	c := o.Components
	if c < 1 || c > min(n-1, p) || o.MaxIterations < 1 || o.Tolerance <= 0 || o.Tolerance >= 1 || !check.Finite(o.Tolerance) || o.RankTolerance <= 0 || o.RankTolerance >= 1 || !check.Finite(o.RankTolerance) {
		return nil, learning.ErrInvalidOption
	}
	pca, err := FitPCA(ctx, e, x, PCAOptions{Components: c})
	if err != nil {
		return nil, err
	}
	axes, variance := pca.Components(), pca.ExplainedVariance()
	scale := make([]float64, c)
	for j, v := range variance {
		if v <= 0 || v/variance[0] <= o.RankTolerance {
			return nil, learning.ErrInvalidOption
		}
		scale[j] = math.Sqrt(v) * math.Sqrt(float64(n-1)/float64(n))
	}
	z, err := pca.Transform(x)
	if err != nil {
		return nil, err
	}
	for i := 0; i < n; i++ {
		for j, v := range z.Row(i) {
			z.Set(i, j, v/scale[j])
		}
	}
	if err := check.Matrix(z); err != nil {
		return nil, err
	}
	w, err := dense.Zeros[float64](c, c)
	if err != nil {
		return nil, learning.ErrDimension
	}
	stats := ICAStats{make([]int, c), true}
	rng := rand.New(rand.NewSource(o.Seed))
	next := make([]float64, c)
	for k := 0; k < c; k++ {
		row := w.Row(k)
		for j := range row {
			row[j] = rng.NormFloat64()
		}
		if !icaNormalize(row, w, k) {
			ok := false
			for j := 0; j < c; j++ {
				clear(row)
				row[j] = 1
				if icaNormalize(row, w, k) {
					ok = true
					break
				}
			}
			if !ok {
				return nil, learning.ErrNonFinite
			}
		}
		converged := false
		for it := 1; it <= o.MaxIterations; it++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			clear(next)
			gprime := 0.
			for i := 0; i < n; i++ {
				if i%256 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
				}
				r := z.Row(i)
				g := math.Tanh(icaDot(r, row))
				gprime += (1 - g*g) / float64(n)
				for j, v := range r {
					next[j] += (v / float64(n)) * g
				}
			}
			for j, v := range row {
				next[j] -= gprime * v
			}
			stats.Iterations[k] = it
			if !icaNormalize(next, w, k) {
				break
			}
			delta := 1 - math.Abs(icaDot(next, row))
			copy(row, next)
			if delta <= o.Tolerance {
				converged = true
				break
			}
		}
		stats.Converged = stats.Converged && converged
	}
	u, err := dense.Zeros[float64](c, p)
	if err != nil {
		return nil, learning.ErrDimension
	}
	mix, err := dense.Zeros[float64](p, c)
	if err != nil {
		return nil, learning.ErrDimension
	}
	for k := 0; k < c; k++ {
		for j := 0; j < p; j++ {
			for l, a := range w.Row(k) {
				u.Row(k)[j] += a * (axes.At(l, j) / scale[l])
				mix.Row(j)[k] += a * (axes.At(l, j) * scale[l])
			}
		}
		largest := 0
		for j, v := range u.Row(k) {
			if math.Abs(v) > math.Abs(u.At(k, largest)) {
				largest = j
			}
		}
		if u.At(k, largest) < 0 {
			for j := 0; j < p; j++ {
				u.Row(k)[j] *= -1
				mix.Row(j)[k] *= -1
			}
		}
	}
	if err := check.Matrix(u); err != nil {
		return nil, err
	}
	if err := check.Matrix(mix); err != nil {
		return nil, err
	}
	m := &ICA{pca.Mean(), u, mix, stats}
	if !stats.Converged {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}
func (m *ICA) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if m == nil || !m.unmixing.Valid() {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(x, len(m.mean)); err != nil {
		return z, err
	}
	a, err := check.Center(x, m.mean)
	if err != nil {
		return z, err
	}
	out, err := dense.Zeros[float64](x.Rows(), m.unmixing.Rows())
	if err != nil {
		return z, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for k := 0; k < out.Cols(); k++ {
			out.Set(i, k, icaDot(a.Row(i), m.unmixing.Row(k)))
		}
	}
	return out, check.Matrix(out)
}
func (m *ICA) InverseTransform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if m == nil || !m.mixing.Valid() {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.mixing.Cols()); err != nil {
		return z, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.mean))
	if err != nil {
		return z, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for j, v := range m.mean {
			out.Set(i, j, v+icaDot(x.Row(i), m.mixing.Row(j)))
		}
	}
	return out, check.Matrix(out)
}

type icaState struct {
	Mean             []float64
	Unmixing, Mixing modelio.Matrix
	Stats            ICAStats
}

func (m *ICA) MarshalBinary() ([]byte, error) {
	if m == nil || !m.unmixing.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("decomposition.ica", icaState{m.mean, modelio.Pack(m.unmixing), modelio.Pack(m.mixing), m.stats})
}
func (m *ICA) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s icaState
	if err := modelio.Decode(b, "decomposition.ica", &s); err != nil {
		return err
	}
	u, err := s.Unmixing.Unpack()
	if err != nil {
		return err
	}
	v, err := s.Mixing.Unpack()
	if err != nil {
		return err
	}
	if u.Rows() > u.Cols() || v.Rows() != u.Cols() || v.Cols() != u.Rows() || !modelio.Vector(s.Mean, u.Cols()) || len(s.Stats.Iterations) != u.Rows() {
		return learning.ErrInvalidOption
	}
	for _, it := range s.Stats.Iterations {
		if it < 1 {
			return learning.ErrInvalidOption
		}
	}
	*m = ICA{s.Mean, u, v, s.Stats}
	return nil
}
