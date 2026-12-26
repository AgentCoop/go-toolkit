package sequence

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/numeric/linalg/decomposition/host"
	"go-toolkit/ds/matrix/dense"
)

// StateSpaceOptions describes x[t]=F*x[t-1]+w[t] and y[t]=H*x[t]+v[t].
// InitialMean/InitialCovariance are the prior for t=0. Q may be positive
// semidefinite (even zero); R and initial covariance must be SPD. Matrices
// F,Q,P0 are D×D, H is M×D, and R is M×M.
type StateSpaceOptions struct {
	Transition, Observation, ProcessCovariance, ObservationCovariance, InitialCovariance dense.Matrix[float64]
	InitialMean                                                                          []float64
}
type StateSpace struct{ opts StateSpaceOptions }
type KalmanState struct {
	Mean       []float64
	Covariance dense.Matrix[float64]
}
type KalmanResult struct {
	PredictedMeans, FilteredMeans             dense.Matrix[float64]
	PredictedCovariances, FilteredCovariances []dense.Matrix[float64]
	LogLikelihood                             float64
}
type SmoothingResult struct {
	Filter      KalmanResult
	Means       dense.Matrix[float64]
	Covariances []dense.Matrix[float64]
}

func stateCopy(s KalmanState) KalmanState {
	return KalmanState{slices.Clone(s.Mean), s.Covariance.Clone()}
}
func cloneStateOptions(o StateSpaceOptions) StateSpaceOptions {
	return StateSpaceOptions{o.Transition.Clone(), o.Observation.Clone(), o.ProcessCovariance.Clone(), o.ObservationCovariance.Clone(), o.InitialCovariance.Clone(), slices.Clone(o.InitialMean)}
}

// psd validates symmetric positive-semidefinite covariance with a scaled
// Cholesky-like test permitting zero pivots and small cancellation errors.
func psd(a dense.Matrix[float64]) error {
	if err := check.Matrix(a); err != nil {
		return err
	}
	n := a.Rows()
	if n != a.Cols() {
		return learning.ErrDimension
	}
	scale := 0.
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			v := a.At(i, j)
			if v != a.At(j, i) {
				return learning.ErrInvalidOption
			}
			scale = max(scale, math.Abs(v))
		}
	}
	if scale == 0 {
		return nil
	}
	l, _ := dense.Zeros[float64](n, n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			v := a.At(i, j) / scale
			for k := 0; k < j; k++ {
				v = math.FMA(-l.At(i, k), l.At(j, k), v)
			}
			if !check.Finite(v) {
				return learning.ErrNonFinite
			}
			if i == j {
				if v < -1e-12 {
					return learning.ErrInvalidOption
				}
				l.Set(i, j, math.Sqrt(max(0, v)))
			} else if l.At(j, j) == 0 {
				if math.Abs(v) > 1e-12 {
					return learning.ErrInvalidOption
				}
			} else {
				l.Set(i, j, v/l.At(j, j))
			}
		}
	}
	return check.Values(l.Data())
}
func NewStateSpace(o StateSpaceOptions) (*StateSpace, error) {
	f, h, q, r, p := o.Transition, o.Observation, o.ProcessCovariance, o.ObservationCovariance, o.InitialCovariance
	d, m := len(o.InitialMean), h.Rows()
	if d < 1 || m < 1 || !f.Valid() || !h.Valid() || !q.Valid() || !r.Valid() || !p.Valid() || f.Rows() != d || f.Cols() != d || h.Cols() != d || q.Rows() != d || q.Cols() != d || p.Rows() != d || p.Cols() != d || r.Rows() != m || r.Cols() != m {
		return nil, learning.ErrDimension
	}
	if check.Values(o.InitialMean) != nil || check.Matrix(f) != nil || check.Matrix(h) != nil {
		return nil, learning.ErrNonFinite
	}
	if err := psd(q); err != nil {
		return nil, err
	}
	if _, err := host.FactorCholesky(context.Background(), m, r.Data()); err != nil {
		return nil, err
	}
	if _, err := host.FactorCholesky(context.Background(), d, p.Data()); err != nil {
		return nil, err
	}
	return &StateSpace{cloneStateOptions(o)}, nil
}
func (m *StateSpace) Parameters() StateSpaceOptions {
	if m == nil {
		return StateSpaceOptions{}
	}
	return cloneStateOptions(m.opts)
}
func (m *StateSpace) InitialState() KalmanState {
	if m == nil {
		return KalmanState{}
	}
	return stateCopy(KalmanState{m.opts.InitialMean, m.opts.InitialCovariance})
}
func multiply(a, b dense.Matrix[float64]) dense.Matrix[float64] {
	out, _ := dense.Zeros[float64](a.Rows(), b.Cols())
	for i := 0; i < a.Rows(); i++ {
		r := out.Row(i)
		for k, v := range a.Row(i) {
			for j, w := range b.Row(k) {
				r[j] = math.FMA(v, w, r[j])
			}
		}
	}
	return out
}
func multiplyTranspose(a, b dense.Matrix[float64]) dense.Matrix[float64] {
	out, _ := dense.Zeros[float64](a.Rows(), b.Rows())
	for i := 0; i < a.Rows(); i++ {
		for j := 0; j < b.Rows(); j++ {
			v := 0.
			for k, x := range a.Row(i) {
				v = math.FMA(x, b.At(j, k), v)
			}
			out.Set(i, j, v)
		}
	}
	return out
}
func matVector(a dense.Matrix[float64], b []float64) []float64 {
	v := make([]float64, a.Rows())
	for i := range v {
		for j, x := range a.Row(i) {
			v[i] = math.FMA(x, b[j], v[i])
		}
	}
	return v
}
func addMatrix(a, b dense.Matrix[float64], factor float64) {
	for i, v := range b.Data() {
		a.Data()[i] = math.FMA(factor, v, a.Data()[i])
	}
}
func symmetric(a dense.Matrix[float64]) error {
	for i := 0; i < a.Rows(); i++ {
		for j := 0; j < i; j++ {
			v := .5*a.At(i, j) + .5*a.At(j, i)
			a.Set(i, j, v)
			a.Set(j, i, v)
		}
	}
	return check.Matrix(a)
}
func (m *StateSpace) validateState(ctx context.Context, s KalmanState) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if m == nil || !m.opts.Transition.Valid() {
		return learning.ErrNotFitted
	}
	d := len(m.opts.InitialMean)
	if len(s.Mean) != d || s.Covariance.Rows() != d || s.Covariance.Cols() != d {
		return learning.ErrDimension
	}
	if err := check.Values(s.Mean); err != nil {
		return err
	}
	return psd(s.Covariance)
}
func (m *StateSpace) predict(ctx context.Context, s KalmanState) (KalmanState, error) {
	if err := ctx.Err(); err != nil {
		return KalmanState{}, err
	}
	f := m.opts.Transition
	mean := matVector(f, s.Mean)
	cov := multiplyTranspose(multiply(f, s.Covariance), f)
	addMatrix(cov, m.opts.ProcessCovariance, 1)
	if err := check.Values(mean); err != nil {
		return KalmanState{}, err
	}
	if err := symmetric(cov); err != nil {
		return KalmanState{}, err
	}
	return KalmanState{mean, cov}, nil
}

// PredictState advances a state distribution by one time step without an observation.
func (m *StateSpace) PredictState(ctx context.Context, s KalmanState) (KalmanState, error) {
	if err := m.validateState(ctx, s); err != nil {
		return KalmanState{}, err
	}
	return m.predict(ctx, s)
}

// rightSolve computes A*B^-1 using B's symmetric Cholesky factor.
func rightSolve(ctx context.Context, a dense.Matrix[float64], f *host.Cholesky) (dense.Matrix[float64], error) {
	out, err := dense.Zeros[float64](a.Rows(), a.Cols())
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < a.Rows(); i++ {
		v, err := f.Solve(ctx, a.Row(i))
		if err != nil {
			return out, err
		}
		copy(out.Row(i), v)
	}
	return out, nil
}
func (m *StateSpace) update(ctx context.Context, s KalmanState, observation []float64) (KalmanState, float64, error) {
	var zero KalmanState
	if err := ctx.Err(); err != nil {
		return zero, 0, err
	}
	h, r := m.opts.Observation, m.opts.ObservationCovariance
	innovation := matVector(h, s.Mean)
	for i, v := range observation {
		innovation[i] = v - innovation[i]
	}
	if err := check.Values(innovation); err != nil {
		return zero, 0, err
	}
	ph := multiplyTranspose(s.Covariance, h)
	innovCov := multiply(h, ph)
	addMatrix(innovCov, r, 1)
	if err := symmetric(innovCov); err != nil {
		return zero, 0, err
	}
	factor, err := host.FactorCholesky(ctx, innovCov.Rows(), innovCov.Data())
	if err != nil {
		return zero, 0, err
	}
	gain, err := rightSolve(ctx, ph, factor)
	if err != nil {
		return zero, 0, err
	}
	delta := matVector(gain, innovation)
	for i, v := range s.Mean {
		delta[i] += v
	}
	if err := check.Values(delta); err != nil {
		return zero, 0, err
	}
	// Joseph update preserves positive semidefiniteness better than subtraction.
	a := multiply(gain, h)
	for i, v := range a.Data() {
		a.Data()[i] = -v
	}
	for i := 0; i < a.Rows(); i++ {
		a.Row(i)[i]++
	}
	cov := multiplyTranspose(multiply(a, s.Covariance), a)
	addMatrix(cov, multiplyTranspose(multiply(gain, r), gain), 1)
	if err := symmetric(cov); err != nil {
		return zero, 0, err
	}
	if err := factor.Whiten(innovation, innovation); err != nil {
		return zero, 0, err
	}
	norm := 0.
	for _, v := range innovation {
		norm = math.FMA(v, v, norm)
	}
	ll := -.5 * (float64(len(observation))*math.Log(2*math.Pi) + factor.LogDet() + norm)
	if !check.Finite(ll) {
		return zero, 0, learning.ErrNonFinite
	}
	return KalmanState{delta, cov}, ll, nil
}

// UpdateState conditions a supplied prior on a single observation. Its
// returned log likelihood is the innovation log density.
func (m *StateSpace) UpdateState(ctx context.Context, prior KalmanState, observation []float64) (KalmanState, float64, error) {
	if err := m.validateState(ctx, prior); err != nil {
		return KalmanState{}, 0, err
	}
	if len(observation) != m.opts.Observation.Rows() {
		return KalmanState{}, 0, learning.ErrDimension
	}
	if err := check.Values(observation); err != nil {
		return KalmanState{}, 0, err
	}
	return m.update(ctx, prior, observation)
}

// Filter returns one-step predictive and filtered marginal distributions.
// The first observation conditions the initial prior (no propagation at t=0).
func (m *StateSpace) Filter(ctx context.Context, x dense.Matrix[float64]) (KalmanResult, error) {
	var zero KalmanResult
	if err := check.Context(ctx); err != nil {
		return zero, err
	}
	if m == nil || !m.opts.Transition.Valid() {
		return zero, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.opts.Observation.Rows()); err != nil {
		return zero, err
	}
	t, d := x.Rows(), len(m.opts.InitialMean)
	pm, err := dense.Zeros[float64](t, d)
	if err != nil {
		return zero, learning.ErrDimension
	}
	fm, err := dense.Zeros[float64](t, d)
	if err != nil {
		return zero, learning.ErrDimension
	}
	pc, fc := make([]dense.Matrix[float64], t), make([]dense.Matrix[float64], t)
	prior := m.InitialState()
	ll := 0.
	for i := 0; i < t; i++ {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		copy(pm.Row(i), prior.Mean)
		pc[i] = prior.Covariance
		state, v, err := m.update(ctx, prior, x.Row(i))
		if err != nil {
			return zero, err
		}
		ll += v
		copy(fm.Row(i), state.Mean)
		fc[i] = state.Covariance
		if i < t-1 {
			prior, err = m.predict(ctx, state)
			if err != nil {
				return zero, err
			}
		}
	}
	if !check.Finite(ll) {
		return zero, learning.ErrNonFinite
	}
	return KalmanResult{pm, fm, pc, fc, ll}, nil
}

// Smooth runs the fixed-interval Rauch–Tung–Striebel backward smoother.
// It requires each inverted one-step predictive covariance to be SPD.
func (m *StateSpace) Smooth(ctx context.Context, x dense.Matrix[float64]) (SmoothingResult, error) {
	var zero SmoothingResult
	f, err := m.Filter(ctx, x)
	if err != nil {
		return zero, err
	}
	t, d := x.Rows(), f.FilteredMeans.Cols()
	mean := f.FilteredMeans.Clone()
	cov := make([]dense.Matrix[float64], t)
	cov[t-1] = f.FilteredCovariances[t-1].Clone()
	for i := t - 2; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		p := f.PredictedCovariances[i+1]
		factor, err := host.FactorCholesky(ctx, d, p.Data())
		if err != nil {
			return zero, err
		}
		j, err := rightSolve(ctx, multiplyTranspose(f.FilteredCovariances[i], m.opts.Transition), factor)
		if err != nil {
			return zero, err
		}
		delta := make([]float64, d)
		for h, v := range mean.Row(i + 1) {
			delta[h] = v - f.PredictedMeans.At(i+1, h)
		}
		shift := matVector(j, delta)
		for h, v := range shift {
			mean.Row(i)[h] += v
		}
		if err := check.Values(mean.Row(i)); err != nil {
			return zero, err
		}
		diff := cov[i+1].Clone()
		addMatrix(diff, p, -1)
		q := f.FilteredCovariances[i].Clone()
		addMatrix(q, multiplyTranspose(multiply(j, diff), j), 1)
		if err := symmetric(q); err != nil {
			return zero, err
		}
		for h := 0; h < d; h++ {
			v := q.At(h, h)
			if v < -1e-10*math.Abs(f.FilteredCovariances[i].At(h, h)) {
				return zero, learning.ErrNonFinite
			}
			if v < 0 {
				q.Set(h, h, 0)
			}
		}
		cov[i] = q
	}
	return SmoothingResult{f, mean, cov}, nil
}

type stateSpaceState struct {
	Transition, Observation, ProcessCovariance, ObservationCovariance, InitialCovariance modelio.Matrix
	InitialMean                                                                          []float64
}

func (m *StateSpace) MarshalBinary() ([]byte, error) {
	if m == nil || !m.opts.Transition.Valid() {
		return nil, learning.ErrNotFitted
	}
	o := m.opts
	return modelio.Encode("sequence.linear-gaussian-state-space", stateSpaceState{modelio.Pack(o.Transition), modelio.Pack(o.Observation), modelio.Pack(o.ProcessCovariance), modelio.Pack(o.ObservationCovariance), modelio.Pack(o.InitialCovariance), o.InitialMean})
}
func (m *StateSpace) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s stateSpaceState
	if err := modelio.Decode(b, "sequence.linear-gaussian-state-space", &s); err != nil {
		return err
	}
	matrices := []modelio.Matrix{s.Transition, s.Observation, s.ProcessCovariance, s.ObservationCovariance, s.InitialCovariance}
	q := make([]dense.Matrix[float64], len(matrices))
	for i, v := range matrices {
		a, err := v.Unpack()
		if err != nil {
			return err
		}
		q[i] = a
	}
	next, err := NewStateSpace(StateSpaceOptions{q[0], q[1], q[2], q[3], q[4], s.InitialMean})
	if err != nil {
		return err
	}
	*m = *next
	return nil
}
