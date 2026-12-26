// Package calibration fits binary probability calibrators on held-out
// decision scores. Higher scores indicate the positive class.
package calibration

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"math"
	"sort"
)

func validate(scores []float64, labels []int) error {
	if len(scores) == 0 || len(scores) != len(labels) {
		return learning.ErrDimension
	}
	if err := check.Values(scores); err != nil {
		return err
	}
	n := 0
	for _, y := range labels {
		if y != 0 && y != 1 {
			return learning.ErrInvalidLabel
		}
		n += y
	}
	if n == 0 || n == len(labels) {
		return learning.ErrInvalidLabel
	}
	return nil
}
func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	v := math.Exp(z)
	return v / (1 + v)
}

// Platt is a sigmoid calibrator. Fit uses smoothed binary targets,
// normalized scores, damped Newton steps, and backtracking.
type Platt struct{ scale, a, b float64 }
type PlattOptions struct {
	MaxIterations int
	Tolerance     float64
}

func FitPlatt(ctx context.Context, scores []float64, labels []int, o PlattOptions) (*Platt, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := validate(scores, labels); err != nil {
		return nil, err
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-8
	}
	if o.MaxIterations < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 {
		return nil, learning.ErrInvalidOption
	}
	scale := 0.
	np := 0
	for i, s := range scores {
		scale = max(scale, math.Abs(s))
		np += labels[i]
	}
	if scale == 0 {
		scale = 1
	}
	nn := len(labels) - np
	hi, lo := float64(np+1)/float64(np+2), 1/float64(nn+2)
	x, y := make([]float64, len(scores)), make([]float64, len(scores))
	for i, s := range scores {
		x[i] = s / scale
		y[i] = lo
		if labels[i] == 1 {
			y[i] = hi
		}
	}
	objective := func(a, b float64) float64 {
		v := 0.
		for i, s := range x {
			z := a*s + b
			v += max(z, 0) - y[i]*z + math.Log1p(math.Exp(-math.Abs(z)))
		}
		return v
	}
	m := &Platt{scale: scale, b: math.Log(float64(np+1) / float64(nn+1))}
	for iter := 0; iter < o.MaxIterations; iter++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		g, h, aa, ab, bb := 0., 0., 1e-12, 0., 1e-12
		for i, s := range x {
			p := sigmoid(m.a*s + m.b)
			r := p - y[i]
			w := p * (1 - p)
			g += r * s
			h += r
			aa += w * s * s
			ab += w * s
			bb += w
		}
		if max(math.Abs(g), math.Abs(h))/float64(len(x)) <= o.Tolerance {
			return m, nil
		}
		det := aa*bb - ab*ab
		if !(det > 0) || !check.Finite(det) {
			return m, learning.ErrNoConvergence
		}
		da, db := (bb*g-ab*h)/det, (aa*h-ab*g)/det
		old := objective(m.a, m.b)
		accepted := false
		for step := 1.; step >= 1e-10; step *= .5 {
			a, b := m.a-step*da, m.b-step*db
			if check.Finite(a) && check.Finite(b) && objective(a, b) < old {
				m.a, m.b = a, b
				accepted = true
				break
			}
		}
		if !accepted {
			return m, learning.ErrNoConvergence
		}
	}
	return m, learning.ErrNoConvergence
}
func (m *Platt) Predict(scores []float64) ([]float64, error) {
	if m == nil || m.scale == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Values(scores); err != nil {
		return nil, err
	}
	v := make([]float64, len(scores))
	for i, s := range scores {
		if m.a == 0 {
			v[i] = sigmoid(m.b)
		} else {
			v[i] = sigmoid(m.a*(s/m.scale) + m.b)
		}
	}
	return v, nil
}

// Isotonic uses pooled adjacent violators on sorted score groups.
// Predictions interpolate between fitted knots and clip outside their range.
type Isotonic struct{ x, y []float64 }

func FitIsotonic(scores []float64, labels []int) (*Isotonic, error) {
	if err := validate(scores, labels); err != nil {
		return nil, err
	}
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool { return scores[idx[i]] < scores[idx[j]] })
	type block struct{ start, end, n, pos int }
	blocks := []block{}
	m := &Isotonic{}
	for i := 0; i < len(idx); {
		j := i
		pos := 0
		for j < len(idx) && scores[idx[j]] == scores[idx[i]] {
			pos += labels[idx[j]]
			j++
		}
		k := len(m.x)
		m.x = append(m.x, scores[idx[i]])
		blocks = append(blocks, block{k, k + 1, j - i, pos})
		for len(blocks) > 1 {
			n := len(blocks)
			a, b := blocks[n-2], blocks[n-1]
			if float64(a.pos)/float64(a.n) <= float64(b.pos)/float64(b.n) {
				break
			}
			blocks[n-2] = block{a.start, b.end, a.n + b.n, a.pos + b.pos}
			blocks = blocks[:n-1]
		}
		i = j
	}
	m.y = make([]float64, len(m.x))
	for _, b := range blocks {
		for i := b.start; i < b.end; i++ {
			m.y[i] = float64(b.pos) / float64(b.n)
		}
	}
	return m, nil
}
func (m *Isotonic) Predict(scores []float64) ([]float64, error) {
	if m == nil || len(m.x) == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Values(scores); err != nil {
		return nil, err
	}
	out := make([]float64, len(scores))
	for i, s := range scores {
		k := sort.SearchFloat64s(m.x, s)
		switch {
		case k == 0:
			out[i] = m.y[0]
		case k == len(m.x):
			out[i] = m.y[k-1]
		case m.x[k] == s:
			out[i] = m.y[k]
		default:
			lo, hi := m.x[k-1], m.x[k]
			f := (s - lo) / (hi - lo)
			if math.IsInf(hi-lo, 0) {
				f = (s/2 - lo/2) / (hi/2 - lo/2)
			}
			out[i] = (1-f)*m.y[k-1] + f*m.y[k]
		}
	}
	return out, nil
}
