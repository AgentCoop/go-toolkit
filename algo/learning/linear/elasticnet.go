package linear

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// ElasticNetOptions specifies mean half-squared error plus Alpha times
// (L1Ratio*|w|_1 + (1-L1Ratio)*|w|_2^2/2). Alpha=0 is unregularized;
// L1Ratio=0 is ridge, L1Ratio=1 is lasso. The intercept is unpenalized.
type ElasticNetOptions struct {
	Alpha, L1Ratio float64
	NoIntercept    bool
	MaxIterations  int
	Tolerance      float64
}
type LassoOptions struct {
	Alpha         float64
	NoIntercept   bool
	MaxIterations int
	Tolerance     float64
}
type ElasticNetStats struct {
	Iterations int
	KKTGap     float64
	Converged  bool
}
type ElasticNet struct {
	coef      []float64
	intercept float64
	stats     ElasticNetStats
}

func (m *ElasticNet) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coef)
}
func (m *ElasticNet) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.intercept
}
func (m *ElasticNet) Stats() ElasticNetStats {
	if m == nil {
		return ElasticNetStats{}
	}
	return m.stats
}
func (m *ElasticNet) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return predict(x, m.coef, m.intercept)
}

// FitLasso uses the same cyclic coordinate solver as ElasticNet.
func FitLasso(ctx context.Context, x dense.Matrix[float64], y []float64, o LassoOptions) (*ElasticNet, error) {
	return FitElasticNet(ctx, x, y, ElasticNetOptions{Alpha: o.Alpha, L1Ratio: 1, NoIntercept: o.NoIntercept, MaxIterations: o.MaxIterations, Tolerance: o.Tolerance})
}
func softThreshold(v, t float64) float64 {
	if v > t {
		return v - t
	}
	if v < -t {
		return v + t
	}
	return 0
}

// FitElasticNet uses native Go coordinate descent and an absolute KKT
// residual stopping criterion. A usable model plus ErrNoConvergence is returned
// at the iteration limit. Features are centered, not standardized.
func FitElasticNet(ctx context.Context, x dense.Matrix[float64], y []float64, o ElasticNetOptions) (*ElasticNet, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Supervised(x, y); err != nil {
		return nil, err
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 2000
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if !check.Finite(o.Alpha) || o.Alpha < 0 || !(o.L1Ratio >= 0 && o.L1Ratio <= 1) || o.MaxIterations < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 {
		return nil, learning.ErrInvalidOption
	}
	n, p := x.Rows(), x.Cols()
	nf := float64(n)
	means := make([]float64, p)
	ym := 0.
	var err error
	if !o.NoIntercept {
		means, err = check.ColumnMeans(x)
		if err != nil {
			return nil, err
		}
		ym, err = check.Mean(y)
		if err != nil {
			return nil, err
		}
	}
	// Feature-major layout makes coordinate updates contiguous.
	z, err := dense.Zeros[float64](p, n)
	if err != nil {
		return nil, learning.ErrDimension
	}
	norm := make([]float64, p)
	r := make([]float64, n)
	for i, v := range y {
		r[i] = v - ym
		for j, a := range x.Row(i) {
			z.Set(j, i, a-means[j])
		}
	}
	if err := check.Values(r); err != nil {
		return nil, err
	}
	if err := check.Values(z.Data()); err != nil {
		return nil, err
	}
	for j := range norm {
		for _, v := range z.Row(j) {
			norm[j] = math.Hypot(norm[j], v/math.Sqrt(nf))
		}
		norm[j] *= norm[j]
	}
	if err := check.Values(norm); err != nil {
		return nil, err
	}
	l1, l2 := o.Alpha*o.L1Ratio, o.Alpha*(1-o.L1Ratio)
	w := make([]float64, p)
	stats := ElasticNetStats{}
	for iter := 0; iter < o.MaxIterations; iter++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j, den := range norm {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			den += l2
			if den == 0 {
				continue
			}
			if !check.Finite(den) {
				return nil, learning.ErrNonFinite
			}
			col := z.Row(j)
			old := w[j]
			rho := 0.
			for i, v := range col {
				rho += (v / nf) * (r[i] + v*old)
			}
			if !check.Finite(rho) {
				return nil, learning.ErrNonFinite
			}
			w[j] = softThreshold(rho, l1) / den
			delta := w[j] - old
			if delta != 0 {
				for i, v := range col {
					r[i] -= v * delta
				}
			}
		}
		if err := check.Values(w); err != nil {
			return nil, err
		}
		if err := check.Values(r); err != nil {
			return nil, err
		}
		// Rebuild residual to avoid drift, then evaluate the coordinate KKT conditions.
		for i, v := range y {
			r[i] = v - ym
		}
		for j, c := range w {
			if c != 0 {
				for i, v := range z.Row(j) {
					r[i] -= v * c
				}
			}
		}
		if err := check.Values(r); err != nil {
			return nil, err
		}
		gap := 0.
		for j, c := range w {
			g := l2 * c
			for i, v := range z.Row(j) {
				g -= (v / nf) * r[i]
			}
			var v float64
			switch {
			case c > 0:
				v = math.Abs(g + l1)
			case c < 0:
				v = math.Abs(g - l1)
			default:
				v = max(0, math.Abs(g)-l1)
			}
			gap = max(gap, v)
		}
		if !check.Finite(gap) {
			return nil, learning.ErrNonFinite
		}
		stats = ElasticNetStats{iter + 1, gap, gap <= o.Tolerance}
		if stats.Converged {
			break
		}
	}
	b := ym
	for j, c := range w {
		b -= means[j] * c
	}
	if !check.Finite(b) {
		return nil, learning.ErrNonFinite
	}
	m := &ElasticNet{w, b, stats}
	if !stats.Converged {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}

type elasticNetState struct {
	Coefficients []float64
	Intercept    float64
	Stats        ElasticNetStats
}

func (m *ElasticNet) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.elastic_net", elasticNetState{m.coef, m.intercept, m.stats})
}
func (m *ElasticNet) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s elasticNetState
	if err := modelio.Decode(b, "linear.elastic_net", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Coefficients, len(s.Coefficients)) || !check.Finite(s.Intercept) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.KKTGap) || s.Stats.KKTGap < 0 {
		return learning.ErrInvalidOption
	}
	*m = ElasticNet{s.Coefficients, s.Intercept, s.Stats}
	return nil
}
