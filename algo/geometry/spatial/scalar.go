// Package spatial provides fixed-size real-valued vectors, matrices,
// quaternions and spatial transformations for geometry and graphics.
// Matrices are column-major and multiply column vectors. Angles are radians.
package spatial

import "math"

// Float permits both float32 and float64, including named types.
type Float interface{ ~float32 | ~float64 }

func IsFinite[T Float](v T) bool   { return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) }
func Radians[T Float](degrees T) T { return degrees * T(math.Pi/180) }
func Degrees[T Float](radians T) T { return radians * T(180/math.Pi) }
func clamp[T Float](x, lo, hi T) T { return min(max(x, lo), hi) }
