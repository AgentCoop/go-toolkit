// Package decomposition contains learned low-dimensional data representations.
package decomposition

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

// PCAOptions selects the number of principal components; zero means all
// min(samples,features) thin-SVD components.
type PCAOptions struct{ Components int }
type PCA struct {
	mean            []float64
	components      dense.Matrix[float64] // one axis per row
	variance, ratio []float64
}

func (m *PCA) Mean() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.mean)
}
func (m *PCA) Components() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.components.Clone()
}
func (m *PCA) ExplainedVariance() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.variance)
}
func (m *PCA) ExplainedVarianceRatio() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.ratio)
}

// FitPCA centers (but does not standardize) observations and computes a
// thin SVD on the selected backend. Variances use n-1 degrees of freedom.
// Output components are ordered by decreasing variance. Their dominant
// coefficient has a nonnegative sign; degenerate eigenspaces are not unique.
func FitPCA(ctx context.Context, e *compute.Execution, x dense.Matrix[float64], o PCAOptions) (model *PCA, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	if err = check.Matrix(x); err != nil {
		return nil, err
	}
	n, p := x.Rows(), x.Cols()
	if n < 2 {
		return nil, learning.ErrDimension
	}
	k := min(n, p)
	c := o.Components
	if c == 0 {
		c = k
	}
	if c < 1 || c > k {
		return nil, learning.ErrInvalidOption
	}
	mean, err := check.ColumnMeans(x)
	if err != nil {
		return nil, err
	}
	centered, err := check.Center(x, mean)
	if err != nil {
		return nil, err
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	a, err := resident.UploadMatrix(ctx, w, n, p, centered.Data())
	if err != nil {
		return nil, err
	}
	u, _, err := resident.AllocMatrix[float64](ctx, w, n, k)
	if err != nil {
		return nil, err
	}
	vh, vflat, err := resident.AllocMatrix[float64](ctx, w, k, p)
	if err != nil {
		return nil, err
	}
	sigma, err := resident.Alloc[float64](ctx, w, k)
	if err != nil {
		return nil, err
	}
	if err = lapack.Float64().GESVD(ctx, e, a, u, vh, sigma, lapack.JacobiOptions{}); err != nil {
		return nil, err
	}
	sig, err := resident.Download(ctx, w, sigma)
	if err != nil {
		return nil, err
	}
	if err = check.Values(sig); err != nil {
		return nil, err
	}
	selected, err := vflat.Slice(0, c*p)
	if err != nil {
		return nil, err
	}
	values, err := resident.Download(ctx, w, selected)
	if err != nil {
		return nil, err
	}
	if err = check.Values(values); err != nil {
		return nil, err
	}
	var totalScaled float64
	for _, s := range sig {
		if s < 0 {
			return nil, learning.ErrNonFinite
		}
		if sig[0] > 0 {
			z := s / sig[0]
			totalScaled += z * z
		}
	}
	variance, ratio := make([]float64, c), make([]float64, c)
	for i := 0; i < c; i++ {
		z := sig[i] / math.Sqrt(float64(n-1))
		variance[i] = z * z
		if totalScaled > 0 {
			q := sig[i] / sig[0]
			ratio[i] = q * q / totalScaled
		}
		row := values[i*p : (i+1)*p]
		maxIdx := 0
		for j, v := range row {
			if math.Abs(v) > math.Abs(row[maxIdx]) {
				maxIdx = j
			}
		}
		if row[maxIdx] < 0 {
			for j := range row {
				row[j] = -row[j]
			}
		}
	}
	if err = check.Values(variance); err != nil {
		return nil, err
	}
	components, err := dense.New(c, p, values)
	if err != nil {
		return nil, err
	}
	return &PCA{mean, components, variance, ratio}, nil
}

// Transform projects centered data into the fitted component space.
func (m *PCA) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || !m.components.Valid() {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Matrix(x); err != nil {
		return dense.Matrix[float64]{}, err
	}
	if x.Cols() != len(m.mean) {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	out, err := dense.Zeros[float64](x.Rows(), m.components.Rows())
	if err != nil {
		return out, err
	}
	for i := 0; i < x.Rows(); i++ {
		for j := 0; j < m.components.Rows(); j++ {
			var v float64
			for q, a := range x.Row(i) {
				v += (a - m.mean[q]) * m.components.At(j, q)
			}
			out.Set(i, j, v)
		}
	}
	if err = check.Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}

// InverseTransform reconstructs in the original feature space using the
// retained principal components and the fitted mean.
func (m *PCA) InverseTransform(scores dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || !m.components.Valid() {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Matrix(scores); err != nil {
		return dense.Matrix[float64]{}, err
	}
	if scores.Cols() != m.components.Rows() {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	out, err := dense.Zeros[float64](scores.Rows(), len(m.mean))
	if err != nil {
		return out, err
	}
	for i := 0; i < scores.Rows(); i++ {
		for j, mean := range m.mean {
			v := mean
			for k, s := range scores.Row(i) {
				v += s * m.components.At(k, j)
			}
			out.Set(i, j, v)
		}
	}
	if err = check.Values(out.Data()); err != nil {
		return dense.Matrix[float64]{}, err
	}
	return out, nil
}
