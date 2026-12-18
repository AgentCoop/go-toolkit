package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

// AXPY64 is the standard float64 AXPY operation.
func AXPY64(ctx context.Context, exec *compute.Execution, y, x view.Vector[float64], alpha float64) error {
	return f64.AXPY(ctx, exec, y, x, alpha)
}

// Scale64 is the standard float64 in-place scaling operation.
func Scale64(ctx context.Context, exec *compute.Execution, x view.Vector[float64], alpha float64) error {
	return f64.Scale(ctx, exec, x, alpha)
}

// Copy64 is the standard float64 vector copy operation.
func Copy64(ctx context.Context, exec *compute.Execution, dst, src view.Vector[float64]) error {
	return f64.Copy(ctx, exec, dst, src)
}

// Dot64 is the standard float64 dot product.
func Dot64(ctx context.Context, exec *compute.Execution, x, y view.Vector[float64]) (float64, error) {
	return f64.Dot(ctx, exec, x, y)
}

// Norm64 returns the standard float64 Euclidean (L2) norm.
func Norm64(ctx context.Context, exec *compute.Execution, x view.Vector[float64]) (float64, error) {
	return f64.Norm2(ctx, exec, x)
}
