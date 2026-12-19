package vector

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/view"
)

var (
	// ErrLengthMismatch reports incompatible vector lengths.
	ErrLengthMismatch = errors.New("compute/ops/vector: length mismatch")
	// ErrOverlappingOutput reports an output with aliased logical elements.
	ErrOverlappingOutput = errors.New("compute/ops/vector: self-overlapping output")
	// ErrAliasing reports possible partial overlap between output and input.
	ErrAliasing = errors.New("compute/ops/vector: unsupported partial alias")
)

func validate[T Number](ctx context.Context, exec *compute.Execution, write bool, v view.Vector[T], other ...view.Vector[T]) error {
	if ctx == nil {
		return compute.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if exec == nil || exec.Device() == nil {
		return compute.ErrInvalidExecution
	}
	if err := v.ValidateFor(exec); err != nil {
		return err
	}
	for _, x := range other {
		if err := x.ValidateFor(exec); err != nil {
			return err
		}
		if x.Len() != v.Len() {
			return fmt.Errorf("%w: %d != %d", ErrLengthMismatch, v.Len(), x.Len())
		}
	}
	if write {
		if v.MaySelfOverlap() {
			return ErrOverlappingOutput
		}
		for _, x := range other {
			if v.Alias(x) == view.MayOverlap {
				return ErrAliasing
			}
		}
	}
	return nil
}

// execute resolves against the execution's own immutable registry while an
// admitted Run lease keeps its provider handle alive. Caller validation must
// have occurred before entry. Failed reductions return their zero result.
func execute[F, R any, T Number](ctx context.Context, exec *compute.Execution, op dispatch.Operation[F],
	invoke func(context.Context, compute.KernelContext, F) (R, error), primary view.Vector[T], other ...view.Vector[T]) (R, error) {
	var zero, result R
	var inline [2]dispatch.VectorOperand
	operands := inline[:1]
	operands[0] = vectorOperand(primary)
	for _, x := range other {
		operands = append(operands, vectorOperand(x))
	}
	info := exec.Device().Info()
	err := exec.Run(ctx, func(c context.Context, k compute.KernelContext) error {
		fn, err := dispatch.ResolveVector(exec.Dispatcher(), op, info, exec.Options().Deterministic, operands...)
		if err != nil {
			return err
		}
		result, err = invoke(c, k, fn)
		return err
	})
	if err != nil {
		return zero, err
	}
	return result, nil
}

// AXPY updates y[i] = y[i] + alpha*x[i]. Exact aliasing is permitted; partial
// overlap and internally aliased output views are rejected before mutation.
func (o Operations[T]) AXPY(ctx context.Context, exec *compute.Execution, y, x view.Vector[T], alpha T) error {
	if err := validate(ctx, exec, true, y, x); err != nil {
		return err
	}
	_, err := execute(ctx, exec, o.AXPYOp, func(c context.Context, k compute.KernelContext, f AXPYKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, y, x, alpha)
	}, y, x)
	return err
}

// Scale updates x[i] = alpha*x[i]. The logical output must be non-overlapping.
func (o Operations[T]) Scale(ctx context.Context, exec *compute.Execution, x view.Vector[T], alpha T) error {
	if err := validate(ctx, exec, true, x); err != nil {
		return err
	}
	_, err := execute(ctx, exec, o.ScaleOp, func(c context.Context, k compute.KernelContext, f ScaleKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, x, alpha)
	}, x)
	return err
}

// Copy assigns dst[i] = src[i]. Exact aliasing is allowed; partial overlap
// is rejected (no implicit temporary storage or device transfer).
func (o Operations[T]) Copy(ctx context.Context, exec *compute.Execution, dst, src view.Vector[T]) error {
	if err := validate(ctx, exec, true, dst, src); err != nil {
		return err
	}
	_, err := execute(ctx, exec, o.CopyOp, func(c context.Context, k compute.KernelContext, f CopyKernel[T]) (struct{}, error) {
		return struct{}{}, f(c, k, dst, src)
	}, dst, src)
	return err
}

// Dot returns sum(x[i]*y[i]), without complex conjugation.
func (o Operations[T]) Dot(ctx context.Context, exec *compute.Execution, x, y view.Vector[T]) (T, error) {
	return o.dot(ctx, exec, o.DotOp, x, y)
}

// DotConj returns sum(conj(x[i])*y[i]), the Hermitian inner product. For real
// operands it is equivalent to Dot.
func (o Operations[T]) DotConj(ctx context.Context, exec *compute.Execution, x, y view.Vector[T]) (T, error) {
	return o.dot(ctx, exec, o.DotConjOp, x, y)
}

func (o Operations[T]) dot(ctx context.Context, exec *compute.Execution, op dispatch.Operation[DotKernel[T]], x, y view.Vector[T]) (T, error) {
	if err := validate(ctx, exec, false, x, y); err != nil {
		var zero T
		return zero, err
	}
	return execute(ctx, exec, op, func(c context.Context, k compute.KernelContext, f DotKernel[T]) (T, error) { return f(c, k, x, y) }, x, y)
}

// Norm1 returns sum(abs(x[i])). Complex abs is Euclidean magnitude, not
// BLAS ASUM's |real|+|imag| convention. Results are float64 for all input types.
func (o Operations[T]) Norm1(ctx context.Context, exec *compute.Execution, x view.Vector[T]) (float64, error) {
	return o.norm(ctx, exec, o.Norm1Op, x)
}

// Norm2 returns the Euclidean norm sqrt(sum(abs(x[i])^2)). Implementations
// must avoid avoidable overflow/underflow from intermediate squaring.
func (o Operations[T]) Norm2(ctx context.Context, exec *compute.Execution, x view.Vector[T]) (float64, error) {
	return o.norm(ctx, exec, o.Norm2Op, x)
}

// NormInf returns max(abs(x[i])). All norm reductions return zero for empty
// vectors and propagate NaN, including when another element is infinite.
func (o Operations[T]) NormInf(ctx context.Context, exec *compute.Execution, x view.Vector[T]) (float64, error) {
	return o.norm(ctx, exec, o.NormInfOp, x)
}

func (o Operations[T]) norm(ctx context.Context, exec *compute.Execution, op dispatch.Operation[NormKernel[T]], x view.Vector[T]) (float64, error) {
	if err := validate(ctx, exec, false, x); err != nil {
		return 0, err
	}
	return execute(ctx, exec, op, func(c context.Context, k compute.KernelContext, f NormKernel[T]) (float64, error) { return f(c, k, x) }, x)
}

func vectorOperand[T view.Scalar](v view.Vector[T]) dispatch.VectorOperand {
	return dispatch.VectorOperand{DType: view.DTypeOf[T](), Length: v.Len(), Stride: v.Stride()}
}
