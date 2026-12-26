package decomposition

import (
	"context"
	"math"
	"math/rand"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

// NMFOptions controls alternating nonnegative least-squares coordinate descent.
type NMFOptions struct {
	Components, MaxIterations, Restarts int
	Tolerance                           float64
	Seed                                int64
}
type NMFStats struct {
	Iterations          int
	ReconstructionError float64
	Converged           bool
}
type NMF struct {
	basis, weights dense.Matrix[float64]
	scale          float64
	opts           NMFOptions
	stats          NMFStats
}

func (m *NMF) Components() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	h := m.basis.Clone()
	for i := 0; i < h.Rows(); i++ {
		for j, v := range h.Row(i) {
			h.Set(i, j, v*m.scale)
		}
	}
	return h
}
func (m *NMF) TrainingWeights() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.weights.Clone()
}
func (m *NMF) Stats() NMFStats {
	if m == nil {
		return NMFStats{}
	}
	return m.stats
}
func nmfOptions(o NMFOptions, n, p int) (NMFOptions, error) {
	if o.Components == 0 {
		o.Components = min(2, min(n, p))
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 500
	}
	if o.Restarts == 0 {
		o.Restarts = 1
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-5
	}
	if o.Components < 1 || o.Components > min(n, p) || o.MaxIterations < 1 || o.Restarts < 1 || o.Tolerance <= 0 || !check.Finite(o.Tolerance) {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func nonnegative(x dense.Matrix[float64]) error {
	if err := check.Matrix(x); err != nil {
		return err
	}
	for _, v := range x.Data() {
		if v < 0 {
			return learning.ErrInvalidOption
		}
	}
	return nil
}
func scaledNonnegative(x dense.Matrix[float64], scale float64) (dense.Matrix[float64], error) {
	a := x.Clone()
	for i := 0; i < a.Rows(); i++ {
		for j, v := range a.Row(i) {
			a.Set(i, j, v/scale)
		}
	}
	return a, check.Matrix(a)
}
func nmfResidual(x, w, h dense.Matrix[float64]) dense.Matrix[float64] {
	r := x.Clone()
	for i := 0; i < x.Rows(); i++ {
		for k, v := range w.Row(i) {
			for j, b := range h.Row(k) {
				r.Row(i)[j] = math.FMA(-v, b, r.At(i, j))
			}
		}
	}
	return r
}

// nmfSweep exactly minimizes each coordinate against the current residual.
func nmfSweep(ctx context.Context, w, h, r dense.Matrix[float64], updateBasis bool) error {
	for k := 0; k < h.Rows(); k++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		b := h.Row(k)
		norm := 0.
		for _, v := range b {
			norm += v * v
		}
		if !check.Finite(norm) {
			return learning.ErrNonFinite
		}
		if norm > 0 {
			for i := 0; i < w.Rows(); i++ {
				if i%256 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				row := r.Row(i)
				dot := 0.
				for j, v := range b {
					dot += v * row[j]
				}
				old := w.At(i, k)
				now := max(0., old+dot/norm)
				d := now - old
				if !check.Finite(now) {
					return learning.ErrNonFinite
				}
				w.Set(i, k, now)
				for j, v := range b {
					row[j] = math.FMA(-d, v, row[j])
				}
			}
		}
		if !updateBasis {
			continue
		}
		norm = 0.
		for i := 0; i < w.Rows(); i++ {
			v := w.At(i, k)
			norm += v * v
		}
		if !check.Finite(norm) {
			return learning.ErrNonFinite
		}
		if norm > 0 {
			for j, old := range b {
				dot := 0.
				for i := 0; i < w.Rows(); i++ {
					dot += w.At(i, k) * r.At(i, j)
				}
				now := max(0., old+dot/norm)
				if !check.Finite(now) {
					return learning.ErrNonFinite
				}
				h.Set(k, j, now)
				d := now - old
				for i := 0; i < w.Rows(); i++ {
					r.Set(i, j, math.FMA(-d, w.At(i, k), r.At(i, j)))
				}
			}
		}
	}
	return check.Matrix(r)
}
func frobenius(x dense.Matrix[float64]) float64 {
	v := 0.
	for _, a := range x.Data() {
		v = math.Hypot(v, a)
	}
	return v
}
func nmfOptimize(ctx context.Context, x, w, h dense.Matrix[float64], o NMFOptions, basis bool) (NMFStats, error) {
	r := nmfResidual(x, w, h)
	prev := frobenius(r)
	initial := frobenius(x)
	if !check.Finite(prev) || !check.Finite(initial) {
		return NMFStats{}, learning.ErrNonFinite
	}
	for it := 1; it <= o.MaxIterations; it++ {
		if err := nmfSweep(ctx, w, h, r, basis); err != nil {
			return NMFStats{}, err
		}
		r = nmfResidual(x, w, h)
		now := frobenius(r)
		if !check.Finite(now) {
			return NMFStats{}, learning.ErrNonFinite
		}
		if now <= o.Tolerance*initial || math.Abs(prev-now) <= o.Tolerance*max(prev, 1e-15) {
			return NMFStats{it, now, true}, nil
		}
		prev = now
	}
	return NMFStats{o.MaxIterations, prev, false}, learning.ErrNoConvergence
}

// FitNMF factors nonnegative X approximately as W*H. Each restart uses a
// deterministic seed; the best reconstruction is returned, even at the limit.
func FitNMF(ctx context.Context, x dense.Matrix[float64], o NMFOptions) (*NMF, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := nonnegative(x); err != nil {
		return nil, err
	}
	o, err := nmfOptions(o, x.Rows(), x.Cols())
	if err != nil {
		return nil, err
	}
	scale := 0.
	for _, v := range x.Data() {
		scale = max(scale, v)
	}
	if scale == 0 {
		scale = 1
	}
	a, err := scaledNonnegative(x, scale)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(o.Seed))
	var best *NMF
	for rep := 0; rep < o.Restarts; rep++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		w, err := dense.Zeros[float64](x.Rows(), o.Components)
		if err != nil {
			return nil, learning.ErrDimension
		}
		h, err := dense.Zeros[float64](o.Components, x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		for i := 0; i < w.Rows(); i++ {
			for j := range w.Row(i) {
				w.Set(i, j, (.1+rng.Float64())/math.Sqrt(float64(o.Components)))
			}
		}
		for i := 0; i < h.Rows(); i++ {
			for j := range h.Row(i) {
				h.Set(i, j, (.1+rng.Float64())/math.Sqrt(float64(o.Components)))
			}
		}
		stats, err := nmfOptimize(ctx, a, w, h, o, true)
		if err != nil && err != learning.ErrNoConvergence {
			return nil, err
		}
		stats.ReconstructionError *= scale
		if !check.Finite(stats.ReconstructionError) {
			return nil, learning.ErrNonFinite
		}
		if best == nil || stats.ReconstructionError < best.stats.ReconstructionError {
			best = &NMF{h, w, scale, o, stats}
		}
	}
	if err := check.Matrix(best.Components()); err != nil {
		return nil, err
	}
	if !best.stats.Converged {
		return best, learning.ErrNoConvergence
	}
	return best, nil
}
func (m *NMF) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.TransformContext(context.Background(), x)
}

// TransformContext solves for nonnegative weights with the fitted basis fixed.
func (m *NMF) TransformContext(ctx context.Context, x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if err := check.Context(ctx); err != nil {
		return z, err
	}
	if m == nil || !m.basis.Valid() {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.basis.Cols()); err != nil {
		return z, err
	}
	if err := nonnegative(x); err != nil {
		return z, err
	}
	a, err := scaledNonnegative(x, m.scale)
	if err != nil {
		return z, err
	}
	w, err := dense.Zeros[float64](x.Rows(), m.basis.Rows())
	if err != nil {
		return z, learning.ErrDimension
	}
	_, err = nmfOptimize(ctx, a, w, m.basis, m.opts, false)
	if err != nil && err != learning.ErrNoConvergence {
		return z, err
	}
	return w, err
}
func (m *NMF) InverseTransform(w dense.Matrix[float64]) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if m == nil || !m.basis.Valid() {
		return z, learning.ErrNotFitted
	}
	if err := check.Prediction(w, m.basis.Rows()); err != nil {
		return z, err
	}
	if err := nonnegative(w); err != nil {
		return z, err
	}
	x, err := dense.Zeros[float64](w.Rows(), m.basis.Cols())
	if err != nil {
		return z, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for k, v := range w.Row(i) {
			for j, b := range m.basis.Row(k) {
				x.Row(i)[j] = math.FMA(v, b, x.At(i, j))
			}
		}
		for j, v := range x.Row(i) {
			x.Set(i, j, v*m.scale)
		}
	}
	return x, check.Matrix(x)
}

type nmfState struct {
	Basis, Weights modelio.Matrix
	Scale          float64
	Options        NMFOptions
	Stats          NMFStats
}

func (m *NMF) MarshalBinary() ([]byte, error) {
	if m == nil || !m.basis.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("decomposition.nmf", nmfState{modelio.Pack(m.basis), modelio.Pack(m.weights), m.scale, m.opts, m.stats})
}
func (m *NMF) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s nmfState
	if err := modelio.Decode(b, "decomposition.nmf", &s); err != nil {
		return err
	}
	h, err := s.Basis.Unpack()
	if err != nil {
		return err
	}
	w, err := s.Weights.Unpack()
	if err != nil {
		return err
	}
	o, err := nmfOptions(s.Options, w.Rows(), h.Cols())
	if err != nil || o != s.Options || w.Cols() != h.Rows() || h.Rows() != o.Components || !check.Finite(s.Scale) || s.Scale <= 0 || nonnegative(h) != nil || nonnegative(w) != nil || s.Stats.Iterations < 1 || s.Stats.Iterations > o.MaxIterations || s.Stats.ReconstructionError < 0 || !check.Finite(s.Stats.ReconstructionError) {
		return learning.ErrInvalidOption
	}
	next := NMF{h, w, s.Scale, o, s.Stats}
	if err := check.Matrix(next.Components()); err != nil {
		return err
	}
	*m = next
	return nil
}
