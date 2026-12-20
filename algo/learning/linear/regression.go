// Package linear implements compute-backed linear models with detached host
// model parameters. Fitting takes host data and an explicit execution.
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
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/ds/matrix/dense"
)

// RegressionOptions configures ordinary or ridge least squares. L2 is
// the coefficient of ||w||² added to the sum of squared residuals. The
// intercept, enabled by default, is never penalized. RCond=0 chooses
// max(rows,cols)*machine epsilon for numerical rank truncation.
type RegressionOptions struct {
	NoIntercept bool
	L2, RCond   float64
}

// Regression is a fitted immutable (through its API) host-side linear model.
type Regression struct {
	coef      []float64
	intercept float64
	rank      int
}

func (m *Regression) Coefficients() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coef)
}
func (m *Regression) Intercept() float64 {
	if m == nil {
		return 0
	}
	return m.intercept
}

// Rank is the numerical rank of the centered design (the augmented design
// when L2>0), not including the intercept.
func (m *Regression) Rank() int {
	if m == nil {
		return 0
	}
	return m.rank
}
func (m *Regression) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return predict(x, m.coef, m.intercept)
}

// FitRegression uses the selected backend's SVD-based GELSS least-squares
// routine. It handles rank-deficient and underdetermined systems by the
// truncated minimum-norm solution; ridge uses an augmented design. Input
// data are not changed. Device workspace is released before returning.
func FitRegression(ctx context.Context, e *compute.Execution, x dense.Matrix[float64], y []float64, o RegressionOptions) (model *Regression, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	if err = check.Supervised(x, y); err != nil {
		return nil, err
	}
	if !check.Finite(o.L2) || o.L2 < 0 || !check.Finite(o.RCond) || o.RCond < 0 || o.RCond >= 1 {
		return nil, learning.ErrInvalidOption
	}
	n, p := x.Rows(), x.Cols()
	mean := make([]float64, p)
	var ymean float64
	if !o.NoIntercept {
		mean, err = check.ColumnMeans(x)
		if err != nil {
			return nil, err
		}
		ymean, err = check.Mean(y)
		if err != nil {
			return nil, err
		}
	}
	rows := n
	if o.L2 > 0 {
		if n > math.MaxInt-p {
			return nil, learning.ErrDimension
		}
		rows += p
	}
	design, err := dense.Zeros[float64](rows, p)
	if err != nil {
		return nil, learning.ErrDimension
	}
	target := make([]float64, rows)
	for i := 0; i < n; i++ {
		if i%256 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}
		for j, v := range x.Row(i) {
			design.Set(i, j, v-mean[j])
		}
		target[i] = y[i] - ymean
	}
	if o.L2 > 0 {
		for j := 0; j < p; j++ {
			design.Set(n+j, j, math.Sqrt(o.L2))
		}
	}
	if err = check.Values(design.Data()); err != nil {
		return nil, err
	}
	if err = check.Values(target); err != nil {
		return nil, err
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	a, err := resident.UploadMatrix(ctx, w, rows, p, design.Data())
	if err != nil {
		return nil, err
	}
	b, err := resident.UploadMatrix(ctx, w, rows, 1, target)
	if err != nil {
		return nil, err
	}
	solution, coef, err := resident.AllocMatrix[float64](ctx, w, p, 1)
	if err != nil {
		return nil, err
	}
	k := min(rows, p)
	u, _, err := resident.AllocMatrix[float64](ctx, w, rows, k)
	if err != nil {
		return nil, err
	}
	vh, _, err := resident.AllocMatrix[float64](ctx, w, k, p)
	if err != nil {
		return nil, err
	}
	sigma, err := resident.Alloc[float64](ctx, w, k)
	if err != nil {
		return nil, err
	}
	rank, err := resident.Alloc[int64](ctx, w, 1)
	if err != nil {
		return nil, err
	}
	rcond := o.RCond
	if rcond == 0 {
		rcond = math.Ldexp(1, -52) * float64(max(rows, p))
	}
	if err = lapack.Float64().GELSS(ctx, e, a, b, solution, u, vh, sigma, rank, rcond, lapack.JacobiOptions{}); err != nil {
		return nil, err
	}
	c, err := resident.Download(ctx, w, coef)
	if err != nil {
		return nil, err
	}
	r, err := resident.Download(ctx, w, rank)
	if err != nil {
		return nil, err
	}
	if err = check.Values(c); err != nil {
		return nil, err
	}
	if r[0] < 0 || r[0] > int64(k) {
		return nil, learning.ErrNonFinite
	}
	intercept := ymean
	for j, v := range c {
		intercept -= mean[j] * v
	}
	if !check.Finite(intercept) {
		return nil, learning.ErrNonFinite
	}
	return &Regression{c, intercept, int(r[0])}, nil
}

func predict(x dense.Matrix[float64], coef []float64, intercept float64) ([]float64, error) {
	if len(coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if x.Cols() != len(coef) {
		return nil, learning.ErrDimension
	}
	out := make([]float64, x.Rows())
	for i := range out {
		v := intercept
		for j, a := range x.Row(i) {
			v += a * coef[j]
		}
		if !check.Finite(v) {
			return nil, learning.ErrNonFinite
		}
		out[i] = v
	}
	return out, nil
}
