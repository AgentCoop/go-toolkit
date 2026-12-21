package nonlinear

import (
	"context"
	"fmt"
	"math"

	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/algo/numeric/linalg/operator"
)

// JacobianProduct evaluates J(x)*v without constructing a matrix.
type JacobianProduct func(ctx context.Context, x, v, out []float64) error
type KrylovOptions struct {
	Newton NewtonOptions
	Linear iterative.Options[float64] // GMRES; Initial and Newton.LinearSolve must be nil
	// Preconditioner can rebuild an inverse approximation at each accepted x.
	// It supersedes Linear.Preconditioner and must remain fixed within GMRES.
	Preconditioner func(context.Context, []float64, []float64) (operator.Operator[float64], error)
}
type KrylovStats struct {
	NewtonStats
	ResidualEvaluations, JacobianProducts, KrylovIterations, PreconditionerApplications int
}

// KrylovWorkspace solves square nonlinear equations using damped,
// matrix-free Newton-GMRES. Nil JVP selects a directional finite difference.
// No n-by-n Jacobian is allocated. Not concurrent-safe.
type KrylovWorkspace struct {
	work          dampedWorkspace
	point, values []float64
}

func (w *KrylovWorkspace) Solve(ctx context.Context, x []float64, residual Function, jvp JacobianProduct, norm Norm, o KrylovOptions) (KrylovStats, error) {
	var stats KrylovStats
	n := len(x)
	if ctx == nil || residual == nil || n == 0 || o.Newton.LinearSolve != nil || o.Linear.Initial != nil || o.Preconditioner != nil && o.Linear.Preconditioner != nil {
		return stats, ErrInvalidOptions
	}
	if err := defaults(&o.Newton); err != nil {
		return stats, err
	}
	if err := ctx.Err(); err != nil {
		return stats, err
	}
	w.point = grow(w.point, n)
	w.values = grow(w.values, n)
	f := func(ctx context.Context, x, r []float64) error {
		stats.ResidualEvaluations++
		return residual(ctx, x, r)
	}
	apply := func(ctx context.Context, out, v []float64) error {
		stats.JacobianProducts++
		if jvp != nil {
			for i := range out {
				out[i] = math.NaN()
			}
			if err := jvp(ctx, x, v, out); err != nil {
				return fmt.Errorf("Jacobian product: %w", err)
			}
			return operator.Check(ctx, out)
		}
		vn := num.Norm(v)
		if vn == 0 {
			clear(out)
			return nil
		}
		xn := num.Norm(x)
		h := 1.4901161193847656e-8 * max(1, xn)
		if !finite(h) || !finite(vn) {
			return ErrNonFinite
		}
		changed := false
		for i, z := range x {
			w.point[i] = z + h*(v[i]/vn)
			changed = changed || w.point[i] != z
		}
		if !changed {
			return ErrNonFinite
		}
		if err := evaluate(ctx, f, w.point, w.values); err != nil {
			return err
		}
		for i, z := range w.values {
			out[i] = ((z - w.work.residual[i]) / h) * vn
		}
		return operator.Check(ctx, out)
	}
	op, err := operator.NewFunc(n, apply)
	if err != nil {
		return stats, err
	}
	correction := func() error {
		linear := o.Linear
		if linear.AbsoluteTolerance == 0 && linear.RelativeTolerance == 0 {
			// Avoid demanding a linear residual smaller than the accuracy of FD Jv.
			linear.RelativeTolerance = 1e-4
		}
		if o.Preconditioner != nil {
			p, e := o.Preconditioner(ctx, x, w.work.residual)
			if e != nil {
				return e
			}
			linear.Preconditioner = p
		}
		for i, v := range w.work.residual {
			w.work.delta[i] = -v
		}
		stats.LinearSolves++
		r, e := iterative.GMRES(ctx, op, w.work.delta, linear)
		stats.KrylovIterations += r.Iterations
		stats.PreconditionerApplications += r.PreconditionerApplications
		if e != nil {
			return fmt.Errorf("Newton GMRES: %w", e)
		}
		copy(w.work.delta, r.X)
		return nil
	}
	err = w.work.run(ctx, x, f, norm, o.Newton, &stats.NewtonStats, correction, nil)
	return stats, err
}
