// Package inspection provides model-agnostic evaluation tools.
package inspection

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"math/rand"
)

type Importance struct {
	Mean, StdDev float64
	Drops        []float64
}

// PermutationImportance measures score degradation on held-out rows. For
// loss metrics set lowerIsBetter. Each feature is independently permuted;
// the original matrix is never mutated. Results follow feature order.
func PermutationImportance[Y any](ctx context.Context, x dense.Matrix[float64], y []Y, predict func(dense.Matrix[float64]) ([]Y, error), score func([]Y, []Y) (float64, error), repeats int, seed int64, lowerIsBetter bool) ([]Importance, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if !x.Valid() || len(y) != x.Rows() {
		return nil, learning.ErrDimension
	}
	if predict == nil || score == nil || repeats < 1 {
		return nil, learning.ErrInvalidOption
	}
	eval := func(v dense.Matrix[float64]) (float64, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		p, err := predict(v)
		if err != nil {
			return 0, err
		}
		if len(p) != len(y) {
			return 0, learning.ErrDimension
		}
		s, err := score(y, p)
		if err != nil {
			return 0, err
		}
		if !check.Finite(s) {
			return 0, learning.ErrNonFinite
		}
		return s, nil
	}
	base, err := eval(x.Clone())
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]Importance, x.Cols())
	for j := range out {
		drops := make([]float64, repeats)
		for r := range drops {
			v := x.Clone()
			perm := rng.Perm(x.Rows())
			for i, k := range perm {
				v.Set(i, j, x.At(k, j))
			}
			s, err := eval(v)
			if err != nil {
				return nil, err
			}
			drops[r] = base - s
			if lowerIsBetter {
				drops[r] = -drops[r]
			}
		}
		mean, err := check.Mean(drops)
		if err != nil {
			return nil, err
		}
		std := 0.
		for _, v := range drops {
			std = math.Hypot(std, (v-mean)/math.Sqrt(float64(repeats)))
		}
		if !check.Finite(std) {
			return nil, learning.ErrNonFinite
		}
		out[j] = Importance{mean, std, drops}
	}
	return out, nil
}
