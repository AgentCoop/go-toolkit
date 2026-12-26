package mathx

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"math"
)

// SmoothStats reports full-batch first-order optimization progress.
type SmoothStats struct {
	Iterations   int
	GradientNorm float64
	Converged    bool
}

// MinimizeSmooth performs monotone gradient descent with Armijo backtracking
// and a safeguarded Barzilai-Borwein trial step. Objective overwrites all
// elements of grad and returns a finite objective value (or nonfinite for a
// rejected trial). The supplied parameter slice is updated only on acceptance.
func MinimizeSmooth(ctx context.Context, w []float64, iterations int, tolerance float64, objective func(w, grad []float64) float64) (SmoothStats, error) {
	g, ng, trial := make([]float64, len(w)), make([]float64, len(w)), make([]float64, len(w))
	value := objective(w, g)
	if !check.Finite(value) || check.Values(g) != nil {
		return SmoothStats{}, learning.ErrNonFinite
	}
	step := 1.
	s := SmoothStats{}
	for i := 0; i <= iterations; i++ {
		if err := ctx.Err(); err != nil {
			return s, err
		}
		inf, norm := 0., 0.
		for _, v := range g {
			inf = max(inf, math.Abs(v))
			norm = math.Hypot(norm, v)
		}
		s = SmoothStats{i, inf, inf <= tolerance}
		if s.Converged {
			return s, nil
		}
		if i == iterations {
			break
		}
		if !check.Finite(norm) {
			return s, learning.ErrNonFinite
		}
		accepted := false
		var newValue float64
		for ls := 0; ls < 80; ls++ {
			if err := ctx.Err(); err != nil {
				return s, err
			}
			changed := false
			for j, v := range w {
				trial[j] = v - step*g[j]
				changed = changed || trial[j] != v
			}
			if !changed {
				break
			}
			newValue = objective(trial, ng)
			// Evaluate decrease as a scaled product to avoid squaring a huge norm.
			decrease := (1e-4 * step * norm) * norm
			if check.Finite(newValue) && check.Values(ng) == nil && newValue <= value-decrease {
				accepted = true
				break
			}
			step *= .5
		}
		if !accepted {
			return s, learning.ErrNoConvergence
		}
		var ss, sy float64
		for j, v := range w {
			d := trial[j] - v
			ss += d * d
			sy += d * (ng[j] - g[j])
		}
		copy(w, trial)
		g, ng = ng, g
		value = newValue
		if ss > 0 && sy > 0 && check.Finite(ss/sy) {
			step = max(1e-15, min(1e15, ss/sy))
		} else {
			step = min(2*step, 1e15)
		}
	}
	return s, learning.ErrNoConvergence
}
