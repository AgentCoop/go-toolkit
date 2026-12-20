// Package initialization provides deterministic, caller-seeded parameter
// initializers for dense row-major matrices (fan-in rows, fan-out columns).
package initialization

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"math"
	"math/rand"
)

// Initializer fills all entries of dst. It must not retain rng or dst.
type Initializer func(rng *rand.Rand, rows, cols int, dst []float64) error

// Fill checks shape and finiteness. A nil initializer means XavierUniform.
func Fill(init Initializer, rng *rand.Rand, rows, cols int, dst []float64) error {
	if rows < 1 || cols < 1 || rows > math.MaxInt/cols || len(dst) != rows*cols {
		return learning.ErrDimension
	}
	if rng == nil {
		return learning.ErrInvalidOption
	}
	if init == nil {
		init = XavierUniform
	}
	// Detect custom initializers that fail to write all entries.
	for i := range dst {
		dst[i] = math.NaN()
	}
	if err := init(rng, rows, cols, dst); err != nil {
		return err
	}
	return check.Values(dst)
}
func Zeros(_ *rand.Rand, _, _ int, dst []float64) error { clear(dst); return nil }
func Ones(_ *rand.Rand, _, _ int, dst []float64) error {
	for i := range dst {
		dst[i] = 1
	}
	return nil
}
func Constant(value float64) Initializer {
	return func(_ *rand.Rand, _, _ int, dst []float64) error {
		if !check.Finite(value) {
			return learning.ErrInvalidOption
		}
		for i := range dst {
			dst[i] = value
		}
		return nil
	}
}
func Uniform(lo, hi float64) Initializer {
	return func(rng *rand.Rand, _, _ int, dst []float64) error {
		if !check.Finite(lo) || !check.Finite(hi) || lo > hi || rng == nil {
			return learning.ErrInvalidOption
		}
		for i := range dst {
			u := rng.Float64()
			dst[i] = (1-u)*lo + u*hi
		}
		return check.Values(dst)
	}
}
func Normal(mean, std float64) Initializer {
	return func(rng *rand.Rand, _, _ int, dst []float64) error {
		if !check.Finite(mean) || !check.Finite(std) || std < 0 || rng == nil {
			return learning.ErrInvalidOption
		}
		for i := range dst {
			dst[i] = mean + std*rng.NormFloat64()
		}
		return check.Values(dst)
	}
}
func XavierUniform(rng *rand.Rand, in, out int, dst []float64) error {
	if in < 1 || out < 1 {
		return learning.ErrDimension
	}
	a := math.Sqrt(6 / (float64(in) + float64(out)))
	return Uniform(-a, a)(rng, in, out, dst)
}
func XavierNormal(rng *rand.Rand, in, out int, dst []float64) error {
	if in < 1 || out < 1 {
		return learning.ErrDimension
	}
	return Normal(0, math.Sqrt(2/(float64(in)+float64(out))))(rng, in, out, dst)
}
func HeUniform(rng *rand.Rand, in, out int, dst []float64) error {
	if in < 1 || out < 1 {
		return learning.ErrDimension
	}
	a := math.Sqrt(6 / float64(in))
	return Uniform(-a, a)(rng, in, out, dst)
}
func HeNormal(rng *rand.Rand, in, out int, dst []float64) error {
	if in < 1 || out < 1 {
		return learning.ErrDimension
	}
	return Normal(0, math.Sqrt(2/float64(in)))(rng, in, out, dst)
}
func LeCunNormal(rng *rand.Rand, in, out int, dst []float64) error {
	if in < 1 || out < 1 {
		return learning.ErrDimension
	}
	return Normal(0, 1/math.Sqrt(float64(in)))(rng, in, out, dst)
}
