// Package accelerated integrates ODEs over compute views on a selected
// CPU or accelerator. The native ode package remains independent of compute.
package accelerated

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/algo/numeric/ode/internal/scheme"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// RHSFunc evaluates dy/dt using the selected execution. y is read-only and
// dy must be completely filled. Callbacks must finish their work before
// returning and must not retain borrowed views.
type RHSFunc func(ctx context.Context, e *compute.Execution, t float64, y, dy view.Vector[float64]) error

// AsyncRHSFunc is a deterministic, side-effect-free device RHS. It must
// enqueue all work on the supplied stream, fill dy completely, tolerate
// nonfinite trial inputs without unsafe accesses, and not retain views.
// Validation is deferred until the trial completes. FSAL methods may reuse
// a derivative without calling the callback again. Do not mix synchronous
// operations or direct host reads with queued accesses.
type AsyncRHSFunc func(ctx context.Context, s *compute.Stream, t float64, y, dy view.Vector[float64]) error

// JacobianFunc fills the dense row-major derivative df/dy, not the implicit
// residual Jacobian. A nil callback selects resident finite differences.
type JacobianFunc func(ctx context.Context, e *compute.Execution, t float64, y view.Vector[float64], jac view.Matrix[float64]) error

// Observer is called with the borrowed, read-only accepted state. Returning
// an error stops integration after the current accepted state.
type Observer func(ctx context.Context, e *compute.Execution, t float64, y view.Vector[float64]) error

type Problem struct {
	Start, End float64
	Initial    view.Vector[float64] // read-only, may have signed strides
	RHS        RHSFunc
	AsyncRHS   AsyncRHSFunc // alternative to RHS; explicit methods only
	Jacobian   JacobianFunc
	Observe    Observer // optional resident observer, including the initial state
}

// Options, methods, tolerances and statistics are identical to the native
// solver. The host Newton.LinearSolve hook is only for the hybrid solver.
type Options = ode.Options

// Result owns the final contiguous device vector Y. Close it before closing
// the execution runtime. Host history is recorded only when FinalOnly=false;
// a host Options.Observe also explicitly requests a snapshot per accepted
// step. The device observer needs no numerical data transfer.
type Result struct {
	T      float64
	Y      view.Vector[float64]
	Times  []float64
	States [][]float64
	Stats  ode.Stats
	owner  *compute.Buffer
	closed bool
}

// Download returns a detached host copy of the final accepted state.
func (r *Result) Download(ctx context.Context) ([]float64, error) {
	if r == nil || r.closed {
		return nil, ode.ErrInvalidProblem
	}
	out := make([]float64, r.Y.Len())
	if err := read(ctx, r.Y, out); err != nil {
		return nil, err
	}
	return out, nil
}

// Close releases final device storage. Idempotent; like Solve, Result
// lifecycle methods must be externally synchronized.
func (r *Result) Close() error {
	if r == nil || r.closed {
		return nil
	}
	r.closed = true
	r.Y = view.Vector[float64]{}
	if r.owner != nil {
		return r.owner.Close()
	}
	return nil
}

// Solve uses synchronous or stream-ordered compute primitives and a host step/Newton controller.
// Numerical work arrays remain on the device; reductions and LAPACK status
// return scalar control data only. No fallback to a different device occurs.
// On integration failure the caller owns the last accepted Result, if nonnil.
func Solve(ctx context.Context, e *compute.Execution, p Problem, o Options) (r *Result, err error) {
	if ctx == nil || e == nil || e.Device() == nil || (p.RHS == nil) == (p.AsyncRHS == nil) || p.Initial.Len() == 0 || !scheme.Finite(p.Start) || !scheme.Finite(p.End) || !scheme.Finite(p.End-p.Start) {
		return nil, ode.ErrInvalidProblem
	}
	if err = p.Initial.ValidateFor(e); err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	spec, err := scheme.Configure(&o, p.Initial.Len())
	if err != nil {
		return nil, err
	}
	if spec.Table == nil && p.AsyncRHS != nil {
		return nil, fmt.Errorf("%w: asynchronous RHS requires an explicit method", ode.ErrInvalidOptions)
	}
	if spec.Table == nil && o.Newton.LinearSolve != nil {
		return nil, fmt.Errorf("%w: host linear solve is supported by ode.Solve, not the device solver", ode.ErrInvalidOptions)
	}
	finite, err := reduction.Float64().PrepareAllFinite(ctx, e, p.Initial)
	if errors.Is(err, compute.ErrUnsupportedKernel) {
		q, err := vector.Float64().NormInf(ctx, e, p.Initial)
		if err != nil {
			return nil, err
		}
		if !scheme.Finite(q) {
			return nil, ode.ErrInvalidProblem
		}
	} else {
		if err != nil {
			return nil, err
		}
		ok, err := finite.Run(ctx)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, ode.ErrInvalidProblem
		}
	}
	a := &arena{exec: e}
	defer func() {
		var keep *compute.Buffer
		if r != nil {
			keep = r.Y.Buffer()
			r.owner = keep
		}
		err = errors.Join(err, a.closeExcept(keep))
	}()
	current, err := allocVector[float64](ctx, a, p.Initial.Len())
	if err != nil {
		return nil, err
	}
	if err = vector.Float64().Copy(ctx, e, current, p.Initial); err != nil {
		return nil, err
	}
	r = &Result{T: p.Start, Y: current}
	record := func() error {
		if !o.FinalOnly || o.Observe != nil {
			snapshot, err := r.Download(ctx)
			if err != nil {
				return err
			}
			if !o.FinalOnly {
				r.Times = append(r.Times, r.T)
				r.States = append(r.States, snapshot)
			}
			if o.Observe != nil {
				if err := o.Observe(r.T, snapshot); err != nil {
					return fmt.Errorf("ode observer: %w", err)
				}
			}
		}
		if p.Observe != nil {
			if err := p.Observe(ctx, e, r.T, r.Y); err != nil {
				return fmt.Errorf("ode device observer: %w", err)
			}
		}
		return ctx.Err()
	}
	if err = record(); err != nil {
		return r, err
	}
	if p.Start == p.End {
		return r, nil
	}
	w, err := newWorkspace(ctx, a, p, o, spec, &r.Stats)
	if err != nil {
		return r, err
	}
	if w.stream != nil {
		// Drain all admitted work before the arena releases any operands.
		defer func() { err = errors.Join(err, w.stream.Close()) }()
	}
	attempt := func(t, target, lastH float64) (float64, error) {
		if o.Adaptive {
			return w.adaptive(ctx, t, target, r.Y)
		}
		return 0, w.step(ctx, t, target, r.Y, w.next, lastH)
	}
	accept := func(t float64) error {
		// Rotate ownership rather than copy accepted data. Rejected trials cannot
		// mutate the last accepted state, and BDF2 retains the preceding state.
		w.previous, r.Y, w.next = r.Y, w.next, w.previous
		if w.stream != nil && w.fsal && (!o.Adaptive || len(w.spec.Table.Low) > 0) {
			// Only the derivative at an accepted endpoint may seed the next step.
			last := len(w.k) - 1
			w.k[0], w.k[last] = w.k[last], w.k[0]
			w.reuseFirst = true
		}
		r.T = t
		return record()
	}
	return r, scheme.Integrate(ctx, p.Start, p.End, o, spec, &r.Stats, attempt, accept)
}
