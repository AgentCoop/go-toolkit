package nonlinear

import (
	"context"
	"fmt"
	"math"

	"go-toolkit/algo/numeric/differentiation"
	"go-toolkit/algo/numeric/internal/num"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
)

// LMOptions configures Levenberg-Marquardt for min ||f(x)||²/2.
// GradientTolerance is an absolute infinity-norm tolerance for J^T f;
// StepTolerance is relative to max(1,||x||). Damping is in squared units.
type LMOptions struct {
	GradientTolerance, StepTolerance, InitialDamping float64
	MaxIterations, MaxTrials                         int
}
type LMReason string

const (
	LMGradient LMReason = "gradient"
	LMStep     LMReason = "step"
	LMLimit    LMReason = "limit"
)

type LMResult struct {
	Converged                                                                    bool
	Reason                                                                       LMReason
	Iterations, ResidualEvaluations, JacobianEvaluations, LinearSolves, Rejected int
	ResidualNorm, GradientNorm, Damping                                          float64
}

// LMWorkspace implements damped nonlinear least squares with a rectangular
// Jacobian (m residuals by len(x) parameters, row-major). The step is solved
// by augmented Householder QR, not by normal equations. Not concurrent-safe.
type LMWorkspace struct {
	fd                                  differentiation.JacobianWorkspace
	r, j, trial, rt, aug, rhs, gradient []float64
}

// Solve mutates x only on an accepted reduction of the residual norm. A nil
// Jacobian selects finite differences. Convergence means a stationary-point
// or small accepted-step criterion, not necessarily zero residual.
func (w *LMWorkspace) Solve(ctx context.Context, x []float64, m int, f, j Function, o LMOptions) (LMResult, error) {
	var out LMResult
	n := len(x)
	if ctx == nil || f == nil || n < 1 || m < 1 || m > math.MaxInt-n || (m+n) > math.MaxInt/n {
		return out, ErrInvalidOptions
	}
	if o.GradientTolerance == 0 {
		o.GradientTolerance = 1e-10
	}
	if o.StepTolerance == 0 {
		o.StepTolerance = 1e-10
	}
	if o.InitialDamping == 0 {
		o.InitialDamping = 1e-3
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if o.MaxTrials == 0 {
		o.MaxTrials = 20
	}
	if !finite(o.GradientTolerance) || !finite(o.StepTolerance) || !finite(o.InitialDamping) || o.GradientTolerance <= 0 || o.StepTolerance <= 0 || o.InitialDamping <= 0 || o.MaxIterations < 1 || o.MaxTrials < 1 {
		return out, ErrInvalidOptions
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	w.r = grow(w.r, m)
	w.rt = grow(w.rt, m)
	w.j = grow(w.j, m*n)
	w.trial = grow(w.trial, n)
	w.aug = grow(w.aug, (m+n)*n)
	w.rhs = grow(w.rhs, m+n)
	w.gradient = grow(w.gradient, n)
	residual := func(c context.Context, y, r []float64) error { out.ResidualEvaluations++; return f(c, y, r) }
	if err := evaluate(ctx, residual, x, w.r); err != nil {
		return out, err
	}
	out.ResidualNorm = num.Norm(w.r)
	out.Damping = o.InitialDamping
	if !finite(out.ResidualNorm) {
		return out, ErrNonFinite
	}
	// Compute the gradient at each accepted state, including the final one.
	for {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		out.JacobianEvaluations++
		if j == nil {
			if err := w.fd.Forward(ctx, differentiation.Function(residual), x, w.r, w.j); err != nil {
				return out, fmt.Errorf("LM finite differences: %w", err)
			}
		} else if err := evaluate(ctx, j, x, w.j); err != nil {
			return out, err
		}
		clear(w.gradient)
		for i, v := range w.r {
			for k := range x {
				w.gradient[k] += w.j[i*n+k] * v
			}
		}
		if !num.AllFinite(w.gradient) {
			return out, ErrNonFinite
		}
		out.GradientNorm = infinityNorm(nil, w.gradient)
		if out.GradientNorm <= o.GradientTolerance {
			out.Converged = true
			out.Reason = LMGradient
			return out, nil
		}
		if out.Iterations >= o.MaxIterations {
			out.Reason = LMLimit
			return out, ErrNoConvergence
		}
		copy(w.aug, w.j)
		clear(w.aug[m*n:])
		for i, v := range w.r {
			w.rhs[i] = -v
		}
		clear(w.rhs[m:])
		accepted := false
		for k := 0; k < o.MaxTrials; k++ {
			if err := ctx.Err(); err != nil {
				return out, err
			}
			if !finite(out.Damping) || out.Damping <= 0 {
				return out, ErrNonFinite
			}
			for i := range x {
				w.aug[(m+i)*n+i] = math.Sqrt(out.Damping)
			}
			out.LinearSolves++
			q, err := host.FactorQR(ctx, m+n, n, w.aug, 0)
			if err != nil {
				return out, err
			}
			if q.Rank() == n {
				step, e := q.Solve(ctx, w.rhs)
				if e != nil {
					return out, e
				}
				for i, v := range x {
					w.trial[i] = v + step[i]
				}
				err = evaluate(ctx, residual, w.trial, w.rt)
				if err != nil && err != ErrNonFinite {
					return out, err
				}
				trialNorm := num.Norm(w.rt)
				if err == nil && finite(trialNorm) && trialNorm < out.ResidualNorm {
					// Compare actual and linearized reduction without squaring a norm
					// that might exceed the representable range.
					old := out.ResidualNorm
					predictedNorm := 0.0
					for i, v := range w.r {
						for k, d := range step {
							v += w.j[i*n+k] * d
						}
						predictedNorm = math.Hypot(predictedNorm, v)
					}
					// Relative reduction in squared norm.
					predicted := (1 - predictedNorm/old) * (1 + predictedNorm/old)
					actual := (1 - trialNorm/old) * (1 + trialNorm/old)
					if predicted > 0 {
						rho := actual / predicted
						if rho > .75 {
							out.Damping = max(math.SmallestNonzeroFloat64, out.Damping/3)
						} else if rho < .25 {
							out.Damping *= 2
						}
					}
					xn := num.Norm(x)
					sn := num.Norm(step)
					if err := ctx.Err(); err != nil {
						return out, err
					}
					copy(x, w.trial)
					copy(w.r, w.rt)
					out.ResidualNorm = trialNorm
					out.Iterations++
					if finite(xn) && finite(sn) && sn <= o.StepTolerance*max(1, xn) {
						// GradientNorm represents the old point; recompute before returning.
						out.JacobianEvaluations++
						if j == nil {
							if e := w.fd.Forward(ctx, differentiation.Function(residual), x, w.r, w.j); e != nil {
								return out, e
							}
						} else if e := evaluate(ctx, j, x, w.j); e != nil {
							return out, e
						}
						clear(w.gradient)
						for i, v := range w.r {
							for k := range x {
								w.gradient[k] += w.j[i*n+k] * v
							}
						}
						if !num.AllFinite(w.gradient) {
							return out, ErrNonFinite
						}
						out.GradientNorm = infinityNorm(nil, w.gradient)
						out.Converged = true
						out.Reason = LMStep
						return out, nil
					}
					accepted = true
					break
				}
			}
			out.Rejected++
			out.Damping *= 10
		}
		if !accepted {
			out.Reason = LMLimit
			return out, ErrNoConvergence
		}
	}
}
