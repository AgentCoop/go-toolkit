package linear

import (
	"context"
	"errors"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/resident"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/ds/matrix/dense"
)

// LogisticOptions configures binary logistic regression. The objective
// is mean binary cross-entropy + L2*||w||²/2. The intercept is not penalized.
// A zero MaxIterations/Tolerance selects 1000/1e-6. Tolerance applies to
// the infinity norm of the objective gradient.
type LogisticOptions struct {
	NoIntercept   bool
	L2            float64
	MaxIterations int
	Tolerance     float64
}
type LogisticStats struct {
	Iterations   int // number of gradient updates
	GradientNorm float64
	Converged    bool
}
type Logistic struct {
	coef      []float64
	intercept float64
	stats     LogisticStats
}

func (m *Logistic) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coef)
}
func (m *Logistic) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.intercept
}
func (m *Logistic) Stats() LogisticStats {
	if m == nil {
		return LogisticStats{}
	}
	return m.stats
}

// DecisionFunction returns linear logits, before the sigmoid.
func (m *Logistic) DecisionFunction(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return predict(x, m.coef, m.intercept)
}

// PredictProba returns the probability of class 1.
func (m *Logistic) PredictProba(x dense.Matrix[float64]) ([]float64, error) {
	out, err := m.DecisionFunction(x)
	if err != nil {
		return nil, err
	}
	for i, z := range out {
		if z >= 0 {
			out[i] = 1 / (1 + math.Exp(-z))
		} else {
			p := math.Exp(z)
			out[i] = p / (1 + p)
		}
	}
	return out, nil
}

// Predict uses threshold 0.5, with ties classified as class 1.
func (m *Logistic) Predict(x dense.Matrix[float64]) ([]int, error) {
	z, err := m.DecisionFunction(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(z))
	for i, v := range z {
		if v >= 0 {
			out[i] = 1
		}
	}
	return out, nil
}

// FitLogistic trains a full-batch gradient method on one execution.
// The design matrix, parameters, residual and gradient stay on the selected
// device; only a scalar gradient norm is read per iteration. A conservative
// Lipschitz bound supplies the step size. Feature scaling and positive L2
// are recommended for conditioning. Iteration exhaustion returns the last
// finite model together with learning.ErrNoConvergence.
func FitLogistic(ctx context.Context, e *compute.Execution, x dense.Matrix[float64], labels []int, o LogisticOptions) (model *Logistic, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	if err = check.Matrix(x); err != nil {
		return nil, err
	}
	if len(labels) != x.Rows() {
		return nil, learning.ErrDimension
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 1000
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.MaxIterations < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || !check.Finite(o.L2) || o.L2 < 0 {
		return nil, learning.ErrInvalidOption
	}
	n, p := x.Rows(), x.Cols()
	y := make([]float64, n)
	positives := 0
	for i, v := range labels {
		if v != 0 && v != 1 {
			return nil, learning.ErrInvalidLabel
		}
		y[i] = float64(v)
		positives += v
	}
	// A fitted intercept has no finite unpenalized optimum for a single
	// observed class. Reject that training set instead of returning a fake fit.
	if positives == 0 || positives == n {
		return nil, learning.ErrInvalidLabel
	}
	cols := p
	if !o.NoIntercept {
		if p == math.MaxInt {
			return nil, learning.ErrDimension
		}
		cols++
	}
	design, err := dense.Zeros[float64](n, cols)
	if err != nil {
		return nil, learning.ErrDimension
	}
	rootN := math.Sqrt(float64(n))
	var fNorm float64
	for i := 0; i < n; i++ {
		if i%256 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}
		row := design.Row(i)
		copy(row, x.Row(i))
		if !o.NoIntercept {
			row[p] = 1
		}
		for _, v := range row {
			fNorm = math.Hypot(fNorm, v/rootN)
		}
	}
	// Hessian <= .25*XᵀX/n + L2*I. Using ||X||_F instead of a
	// spectral norm avoids another factorization.
	L := (0.5*fNorm)*(0.5*fNorm) + o.L2
	if !check.Finite(L) {
		return nil, learning.ErrNonFinite
	}
	step := 1.0
	if L > 0 {
		step = 1 / L
		if !check.Finite(step) {
			return nil, learning.ErrNonFinite
		}
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	a, err := resident.UploadMatrix(ctx, w, n, cols, design.Data())
	if err != nil {
		return nil, err
	}
	target, err := resident.Upload(ctx, w, y)
	if err != nil {
		return nil, err
	}
	weights, err := resident.Alloc[float64](ctx, w, cols)
	if err != nil {
		return nil, err
	}
	grad, err := resident.Alloc[float64](ctx, w, cols)
	if err != nil {
		return nil, err
	}
	res, err := resident.Alloc[float64](ctx, w, n)
	if err != nil {
		return nil, err
	}
	wg, err := weights.Slice(0, p)
	if err != nil {
		return nil, err
	}
	gg, err := grad.Slice(0, p)
	if err != nil {
		return nil, err
	}
	v := vector.Float64()
	mat := linalg.Float64()
	ew := elementwise.Float64()
	if err = v.Fill(ctx, e, weights, 0); err != nil {
		return nil, err
	}
	var stats LogisticStats
	for {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		if err = mat.GEMV(ctx, e, res, a, weights, 1, 0); err != nil {
			return nil, err
		}
		if err = ew.Sigmoid(ctx, e, res, res); err != nil {
			return nil, err
		}
		if err = v.Sub(ctx, e, res, target); err != nil {
			return nil, err
		}
		if err = mat.GEMV(ctx, e, grad, a.Transpose(), res, 1/float64(n), 0); err != nil {
			return nil, err
		}
		if o.L2 > 0 {
			if err = v.AXPY(ctx, e, gg, wg, o.L2); err != nil {
				return nil, err
			}
		}
		stats.GradientNorm, err = v.NormInf(ctx, e, grad)
		if err != nil {
			return nil, err
		}
		if !check.Finite(stats.GradientNorm) {
			return nil, learning.ErrNonFinite
		}
		if stats.GradientNorm <= o.Tolerance {
			stats.Converged = true
			break
		}
		if stats.Iterations == o.MaxIterations {
			break
		}
		if err = v.AXPY(ctx, e, weights, grad, -step); err != nil {
			return nil, err
		}
		stats.Iterations++
	}
	values, err := resident.Download(ctx, w, weights)
	if err != nil {
		return nil, err
	}
	if err = check.Values(values); err != nil {
		return nil, err
	}
	var intercept float64
	if !o.NoIntercept {
		intercept = values[p]
	}
	model = &Logistic{slices.Clone(values[:p]), intercept, stats}
	if !stats.Converged {
		return model, learning.ErrNoConvergence
	}
	return model, nil
}
