package autodiff

import (
	"slices"
)

// WithGradient constructs a dual value from arbitrary sparse derivatives.
// It owns a canonical sorted copy; duplicate indices are summed.
func WithGradient(value float64, gradient []Derivative) Dual {
	g := slices.Clone(gradient)
	slices.SortStableFunc(g, func(a, b Derivative) int {
		if a.Index < b.Index {
			return -1
		}
		if a.Index > b.Index {
			return 1
		}
		return 0
	})
	out := g[:0]
	for _, d := range g {
		if len(out) > 0 && out[len(out)-1].Index == d.Index {
			out[len(out)-1].Value += d.Value
		} else {
			out = append(out, d)
		}
	}
	out = slices.DeleteFunc(out, func(d Derivative) bool { return d.Value == 0 })
	return Dual{Value: value, gradient: out}
}
