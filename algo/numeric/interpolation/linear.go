// Package interpolation provides reusable numerical interpolation methods.
package interpolation

import (
	"fmt"
	"math"
	"slices"
	"sort"
)

// Linear is an immutable piecewise-linear table with endpoint clamping.
type Linear struct{ x, y []float64 }

func NewLinear(x, y []float64) (*Linear, error) {
	if len(x) != len(y) || len(x) < 2 {
		return nil, fmt.Errorf("interpolation: invalid table length")
	}
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.IsNaN(y[i]) || math.IsInf(y[i], 0) || (i > 0 && v <= x[i-1]) {
			return nil, fmt.Errorf("interpolation: knots must be finite and strictly increasing")
		}
	}
	return &Linear{slices.Clone(x), slices.Clone(y)}, nil
}
func (t *Linear) ValueSlope(x float64) (float64, float64) {
	if math.IsNaN(x) {
		return math.NaN(), math.NaN()
	}
	if x < t.x[0] {
		return t.y[0], 0
	}
	n := len(t.x)
	if x >= t.x[n-1] {
		return t.y[n-1], 0
	}
	i := sort.Search(n, func(i int) bool { return t.x[i] > x }) - 1
	m := (t.y[i+1] - t.y[i]) / (t.x[i+1] - t.x[i])
	return t.y[i] + m*(x-t.x[i]), m
}
