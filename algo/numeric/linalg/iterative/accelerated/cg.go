package accelerated

import (
	"context"
	"errors"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/iterative"
	"go-toolkit/compute"
	"go-toolkit/compute/device"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

var ErrClosed = errors.New("iterative/accelerated: workspace is closed")

type Options[T Scalar] struct {
	RelativeTolerance, AbsoluteTolerance float64
	MaxIterations                        int
	ResidualCheckInterval                int
	Preconditioner                       Operator[T]
}

// CGWorkspace owns five resident n-element scratch vectors for repeated CG
// or PCG solves. It is not safe for concurrent calls and must be closed before
// its runtime. x and b are caller-owned, disjoint resident views.
type CGWorkspace[T Scalar] struct {
	e                 *compute.Execution
	n                 int
	ops               vector.Operations[T]
	r, z, p, q, truth view.Vector[T]
	buffer            *compute.Buffer
	closed            bool
}

func NewCGWorkspace[T Scalar](ctx context.Context, e *compute.Execution, n int) (*CGWorkspace[T], error) {
	if ctx == nil || e == nil || e.Device() == nil || n < 1 || n > math.MaxInt/5/view.DTypeOf[T]().Size() {
		return nil, iterative.ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	w := &CGWorkspace[T]{e: e, n: n, ops: vectorOps[T]()}
	var matrix view.Matrix[T]
	var err error
	if e.Device().ID().Kind == device.KindCPU {
		matrix, err = view.NewMatrix(e.Device(), make([]T, 5*n), 5, n)
	} else {
		w.buffer, err = e.Allocate(ctx, 5*n*view.DTypeOf[T]().Size())
		if err == nil {
			matrix, err = view.NewBufferMatrix[T](w.buffer, 5, n)
		}
	}
	if err == nil {
		for i, v := range []*view.Vector[T]{&w.r, &w.z, &w.p, &w.q, &w.truth} {
			*v, err = matrix.Row(i)
			if err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, errors.Join(err, w.Close())
	}
	return w, nil
}
func (w *CGWorkspace[T]) Close() error {
	if w == nil || w.closed {
		return nil
	}
	w.closed = true
	var err error
	if w.buffer != nil {
		err = w.buffer.Close()
		w.buffer = nil
	}
	w.r = view.Vector[T]{}
	w.z = view.Vector[T]{}
	w.p = view.Vector[T]{}
	w.q = view.Vector[T]{}
	w.truth = view.Vector[T]{}
	return err
}

// CG runs a one-shot resident CG/PCG solve. x initially contains the guess;
// on termination it contains the last iterate. All numerical vectors stay on
// the execution device. Scalar reductions are synchronized for convergence
// and recurrence decisions. Supply a reusable workspace for repeated solves.
func CG[T Scalar](ctx context.Context, e *compute.Execution, a Operator[T], x, b view.Vector[T], o Options[T]) (stats iterative.Stats, err error) {
	w, err := NewCGWorkspace[T](ctx, e, x.Len())
	if err != nil {
		return stats, err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	return w.Solve(ctx, a, x, b, o)
}
func (w *CGWorkspace[T]) Solve(ctx context.Context, a Operator[T], x, b view.Vector[T], o Options[T]) (stats iterative.Stats, err error) {
	if w == nil || w.closed {
		return stats, ErrClosed
	}
	if w.e == nil || ctx == nil || a == nil || a.Dimension() != w.n || x.Len() != w.n || b.Len() != w.n || o.Preconditioner != nil && o.Preconditioner.Dimension() != w.n {
		return stats, iterative.ErrDimension
	}
	if err = ctx.Err(); err != nil {
		return
	}
	if err = x.ValidateFor(w.e); err != nil {
		return
	}
	if err = b.ValidateFor(w.e); err != nil {
		return
	}
	if x.MaySelfOverlap() || x.Alias(b) != view.Disjoint {
		return stats, vector.ErrAliasing
	}
	if o.MaxIterations < 0 || o.ResidualCheckInterval < 0 || o.RelativeTolerance < 0 || o.AbsoluteTolerance < 0 || !num.FiniteReal(o.RelativeTolerance) || !num.FiniteReal(o.AbsoluteTolerance) {
		return stats, iterative.ErrInvalidOptions
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 1000
	}
	if o.ResidualCheckInterval == 0 {
		o.ResidualCheckInterval = 25
	}
	if o.RelativeTolerance == 0 && o.AbsoluteTolerance == 0 {
		o.RelativeTolerance = 1e-8
	}
	stats.Reason = iterative.StopFailure
	ops, e := w.ops, w.e
	norm := func(v view.Vector[T]) (float64, error) {
		n, err := ops.Norm2(ctx, e, v)
		if err != nil {
			return 0, err
		}
		if !num.FiniteReal(n) {
			return 0, iterative.ErrNonFinite
		}
		return n, nil
	}
	bnorm, err := norm(b)
	if err != nil {
		return stats, err
	}
	tol := max(o.AbsoluteTolerance, o.RelativeTolerance*bnorm)
	if !num.FiniteReal(tol) {
		return stats, iterative.ErrInvalidOptions
	}
	// Validate the initial guess, including custom operators that ignore some
	// coordinates, without downloading its numerical values.
	if _, err = norm(x); err != nil {
		return
	}
	matvec := func(dst, src view.Vector[T]) error {
		stats.MatrixProducts++
		return a.Apply(ctx, e, dst, src)
	}
	residual := func(dst view.Vector[T]) error {
		if err := matvec(w.q, x); err != nil {
			return err
		}
		if err := ops.LinearCombination(ctx, e, dst, []view.Vector[T]{b, w.q}, []T{1, -1}); err != nil {
			return err
		}
		r, err := norm(dst)
		if err != nil {
			return err
		}
		stats.ResidualNorm = r
		stats.RelativeResidual = r
		if bnorm != 0 {
			stats.RelativeResidual = r / bnorm
		}
		return nil
	}
	success := func() (iterative.Stats, error) {
		stats.Converged = true
		stats.Reason = iterative.StopConverged
		return stats, nil
	}
	stop := func(reason error) (iterative.Stats, error) {
		if err := residual(w.truth); err != nil {
			return stats, err
		}
		if stats.ResidualNorm <= tol {
			return success()
		}
		if errors.Is(reason, iterative.ErrNoConvergence) {
			stats.Reason = iterative.StopIterationLimit
		} else {
			stats.Reason = iterative.StopBreakdown
		}
		return stats, reason
	}
	positive := func(v, z view.Vector[T]) (float64, error) {
		dot, err := ops.DotConj(ctx, e, v, z)
		if err != nil {
			return 0, err
		}
		if !num.Finite(dot) {
			return 0, iterative.ErrNonFinite
		}
		real, imag := num.Real(dot), math.Abs(num.Imag(dot))
		if imag != 0 {
			nv, err := norm(v)
			if err != nil {
				return 0, err
			}
			nz, err := norm(z)
			if err != nil {
				return 0, err
			}
			if nv == 0 || nz == 0 || imag/nv/nz > 128*(math.Nextafter(1, 2)-1) {
				return 0, iterative.ErrNotHermitian
			}
		}
		if real <= 0 {
			return 0, iterative.ErrNotPositiveDefinite
		}
		return real, nil
	}
	if err = residual(w.r); err != nil {
		return
	}
	stats.InitialResidualNorm = stats.ResidualNorm
	if stats.ResidualNorm <= tol {
		return success()
	}
	rhoOld := 0.
	restart := true
	for stats.Iterations < o.MaxIterations {
		if err = ctx.Err(); err != nil {
			return
		}
		if o.Preconditioner == nil {
			err = ops.Copy(ctx, e, w.z, w.r)
		} else {
			stats.PreconditionerApplications++
			err = o.Preconditioner.Apply(ctx, e, w.z, w.r)
		}
		if err != nil {
			return
		}
		rho, er := positive(w.r, w.z)
		if er != nil {
			if errors.Is(er, iterative.ErrNotPositiveDefinite) || errors.Is(er, iterative.ErrNotHermitian) {
				return stop(er)
			}
			return stats, er
		}
		if restart {
			err = ops.Copy(ctx, e, w.p, w.z)
			restart = false
		} else {
			beta := rho / rhoOld
			if !num.FiniteReal(beta) {
				return stats, iterative.ErrNonFinite
			}
			err = ops.AXPBY(ctx, e, w.p, w.z, T(1), num.FromReal[T](beta))
		}
		if err != nil {
			return
		}
		if err = matvec(w.q, w.p); err != nil {
			return
		}
		curvature, er := positive(w.p, w.q)
		if er != nil {
			if errors.Is(er, iterative.ErrNotPositiveDefinite) || errors.Is(er, iterative.ErrNotHermitian) {
				return stop(er)
			}
			return stats, er
		}
		alpha := rho / curvature
		if !num.FiniteReal(alpha) {
			return stats, iterative.ErrNonFinite
		}
		if err = ops.AXPY(ctx, e, x, w.p, num.FromReal[T](alpha)); err != nil {
			return
		}
		if err = ops.AXPY(ctx, e, w.r, w.q, num.FromReal[T](-alpha)); err != nil {
			return
		}
		stats.Iterations++
		rec, er := norm(w.r)
		if er != nil {
			return stats, er
		}
		apparent := rec <= tol
		if apparent || stats.Iterations%o.ResidualCheckInterval == 0 || stats.Iterations == o.MaxIterations {
			if err = residual(w.truth); err != nil {
				return
			}
			if stats.ResidualNorm <= tol {
				return success()
			}
			if apparent {
				if err = ops.Copy(ctx, e, w.r, w.truth); err != nil {
					return
				}
				restart = true
				stats.Restarts++
			}
		}
		rhoOld = rho
	}
	return stop(iterative.ErrNoConvergence)
}
