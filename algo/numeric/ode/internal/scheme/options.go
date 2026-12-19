// Package scheme contains storage-independent integration formulas and control flow.
package scheme

import (
	"errors"
	"go-toolkit/algo/numeric/linalg/direct"
	"go-toolkit/algo/numeric/nonlinear"
	"math"
	"slices"
)

var (
	ErrInvalidProblem = errors.New("ode: invalid initial-value problem")
	ErrInvalidOptions = errors.New("ode: invalid solver options")
	ErrNonFinite      = errors.New("ode: nonfinite numerical value")
	ErrStepUnderflow  = errors.New("ode: step cannot be reduced or represented")
	ErrMaxSteps       = errors.New("ode: maximum step attempts exceeded")
)

// Method identifies a concrete integration formula.
type Method string

const (
	Euler             Method = "euler"
	Heun              Method = "heun"
	Midpoint          Method = "midpoint"
	RK3               Method = "rk3"
	RK4               Method = "rk4"
	BogackiShampine23 Method = "bs23"
	DormandPrince45   Method = "dp45"
	RK23                     = BogackiShampine23
	RK45                     = DormandPrince45
	BackwardEuler     Method = "backward-euler"
	Trapezoidal       Method = "trapezoidal"
	ImplicitMidpoint  Method = "implicit-midpoint"
	BDF2              Method = "bdf2"
)

// Observer receives every accepted state, including the initial state, in
// integration order. The slice is read-only and borrowed until return.
// An error stops integration after the current accepted state.
type Observer func(t float64, y []float64) error

// Options configures integration. All step lengths are nonnegative magnitudes
// independent of the direction of integration.
type Options struct {
	Method           Method                  // zero: RK4 (fixed) or RK45 (adaptive)
	Step             float64                 // fixed or initial step; zero: span/100, limited by MaxStep
	Adaptive         bool                    // embedded pair or step doubling; BDF2 currently fixed-step
	AbsTol, RelTol   float64                 // zero selects 1e-9 and 1e-6 respectively
	AbsTolerances    []float64               // optional positive absolute tolerance per component
	MinStep, MaxStep float64                 // zero: representability limit / interval length
	MaxSteps         int                     // attempts, including rejections; zero: 1,000,000
	Newton           nonlinear.NewtonOptions // implicit residual tolerance defaults to .01 in the weighted norm
	Observe          Observer
	FinalOnly        bool // omit the accepted-step history (T/Y and Observe are unaffected)
}

// Stats exposes work performed, including rejected adaptive steps. Callback
// evaluations and Newton work include failed attempts.
type Stats struct {
	Attempts, Accepted, Rejected                     int
	FunctionEvaluations, JacobianEvaluations         int
	NewtonIterations, LinearSolves, NewtonBacktracks int
}

func NormalizeOptions(o *Options, n int) error {
	for _, v := range []float64{o.Step, o.MinStep, o.MaxStep, o.AbsTol, o.RelTol} {
		if !Finite(v) || v < 0 {
			return ErrInvalidOptions
		}
	}
	if o.MaxStep > 0 && o.MinStep > o.MaxStep {
		return ErrInvalidOptions
	}
	if o.MaxSteps < 0 {
		return ErrInvalidOptions
	}
	if o.MaxSteps == 0 {
		o.MaxSteps = 1_000_000
	}
	if o.AbsTol == 0 {
		o.AbsTol = 1e-9
	}
	if o.RelTol == 0 {
		o.RelTol = 1e-6
	}
	if o.AbsTolerances != nil {
		if len(o.AbsTolerances) != n {
			return ErrInvalidOptions
		}
		for _, v := range o.AbsTolerances {
			if !Finite(v) || v <= 0 {
				return ErrInvalidOptions
			}
		}
		o.AbsTolerances = slices.Clone(o.AbsTolerances)
	}
	if o.Newton.Tolerance == 0 {
		o.Newton.Tolerance = .01
	}
	if !Finite(o.Newton.Tolerance) || o.Newton.Tolerance <= 0 || o.Newton.MaxIterations < 0 || o.Newton.MinIterations < 0 || o.Newton.MaxBacktracks < 0 {
		return ErrInvalidOptions
	}
	// A nonzero residual should get at least one Newton correction even if
	// it is below tolerance, so small but cumulative fixed steps do not freeze.
	if o.Newton.MinIterations == 0 {
		o.Newton.MinIterations = 1
	}
	maxIterations := o.Newton.MaxIterations
	if maxIterations == 0 {
		maxIterations = 20
	}
	if o.Newton.MinIterations > maxIterations {
		return ErrInvalidOptions
	}
	return nil
}

// CallbackError prevents adaptive rejection logic from swallowing user errors,
// even when a callback happens to return a numerical sentinel.
type CallbackError struct {
	Kind string
	Err  error
}

func (e *CallbackError) Error() string { return "ode " + e.Kind + ": " + e.Err.Error() }
func (e *CallbackError) Unwrap() error { return e.Err }
func CanRetry(err error) bool {
	var cb *CallbackError
	if errors.As(err, &cb) {
		return false
	}
	return errors.Is(err, ErrNonFinite) || errors.Is(err, nonlinear.ErrNonFinite) || errors.Is(err, nonlinear.ErrNoConvergence) || errors.Is(err, direct.ErrSingular) || errors.Is(err, direct.ErrNonFinite)
}
func Finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
