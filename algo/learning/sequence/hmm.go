package sequence

import (
	"context"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

// HMM is a discrete hidden Markov model, with contiguous zero-based state
// and observation-symbol IDs. It owns normalized probabilities and log copies.
type HMM struct {
	initial                    []float64
	transition, emission       dense.Matrix[float64]
	logInitial                 []float64
	logTransition, logEmission dense.Matrix[float64]
	stats                      HMMStats
}
type HMMStats struct {
	Iterations    int
	Converged     bool
	LogLikelihood float64
}

func NewHMM(initial []float64, transition, emission dense.Matrix[float64]) (*HMM, error) {
	k := len(initial)
	if k < 1 || !transition.Valid() || !emission.Valid() || transition.Rows() != k || transition.Cols() != k || emission.Rows() != k {
		return nil, learning.ErrDimension
	}
	if !modelio.Probabilities(initial, k) {
		return nil, learning.ErrInvalidOption
	}
	for i := 0; i < k; i++ {
		if !modelio.Probabilities(transition.Row(i), k) || !modelio.Probabilities(emission.Row(i), emission.Cols()) {
			return nil, learning.ErrInvalidOption
		}
	}
	// Keep validated probability values within modelio’s unit-sum tolerance
	// so round-trip serialization is deterministic.
	m := &HMM{initial: slices.Clone(initial), transition: transition.Clone(), emission: emission.Clone(), logInitial: slices.Clone(initial), logTransition: transition.Clone(), logEmission: emission.Clone()}
	for i, v := range m.logInitial {
		m.logInitial[i] = math.Log(v)
	}
	for i, v := range m.logTransition.Data() {
		m.logTransition.Data()[i] = math.Log(v)
	}
	for i, v := range m.logEmission.Data() {
		m.logEmission.Data()[i] = math.Log(v)
	}
	return m, nil
}
func (m *HMM) States() int {
	if m == nil {
		return 0
	}
	return len(m.initial)
}
func (m *HMM) Symbols() int {
	if m == nil {
		return 0
	}
	return m.emission.Cols()
}
func (m *HMM) Initial() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.initial)
}
func (m *HMM) Transitions() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.transition.Clone()
}
func (m *HMM) Emissions() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.emission.Clone()
}
func (m *HMM) Stats() HMMStats {
	if m == nil {
		return HMMStats{}
	}
	return m.stats
}
func (m *HMM) potentials(ctx context.Context, observations []int) (chain, error) {
	if err := check.Context(ctx); err != nil {
		return chain{}, err
	}
	if m == nil || m.States() == 0 {
		return chain{}, learning.ErrNotFitted
	}
	if len(observations) == 0 {
		return chain{}, learning.ErrDimension
	}
	e, err := dense.Zeros[float64](len(observations), m.States())
	if err != nil {
		return chain{}, learning.ErrDimension
	}
	for i, v := range observations {
		if err := ctx.Err(); err != nil {
			return chain{}, err
		}
		if v < 0 || v >= m.Symbols() {
			return chain{}, learning.ErrInvalidLabel
		}
		for j := 0; j < m.States(); j++ {
			e.Set(i, j, m.logEmission.At(j, v))
		}
	}
	return chain{m.logInitial, make([]float64, m.States()), m.logTransition, e}, nil
}

// LogLikelihood returns -Inf without error for a valid but impossible sequence.
func (m *HMM) LogLikelihood(ctx context.Context, observations []int) (float64, error) {
	c, err := m.potentials(ctx, observations)
	if err != nil {
		return 0, err
	}
	_, z, err := c.forward(ctx)
	return z, err
}

type HMMPosterior struct {
	LogLikelihood float64
	States        dense.Matrix[float64]
	Transitions   []dense.Matrix[float64]
}

// ForwardBackward returns smoothed state marginals (T×K) and adjacent pair
// marginals (T-1 matrices of K×K). Posterior rejects impossible sequences.
func (m *HMM) ForwardBackward(ctx context.Context, observations []int) (HMMPosterior, error) {
	c, err := m.potentials(ctx, observations)
	if err != nil {
		return HMMPosterior{}, err
	}
	a, b, z, err := c.fb(ctx)
	if err != nil {
		return HMMPosterior{}, err
	}
	gamma, err := c.marginals(ctx, a, b)
	if err != nil {
		return HMMPosterior{}, err
	}
	pairs := make([]dense.Matrix[float64], len(observations)-1)
	for i := range pairs {
		if err := ctx.Err(); err != nil {
			return HMMPosterior{}, err
		}
		pairs[i], err = dense.Zeros[float64](m.States(), m.States())
		if err != nil {
			return HMMPosterior{}, learning.ErrDimension
		}
		if err := c.pair(i, a, b, pairs[i].Data()); err != nil {
			return HMMPosterior{}, err
		}
	}
	return HMMPosterior{z, gamma, pairs}, nil
}

// Filter returns state probabilities conditioned only on observations so far.
func (m *HMM) Filter(ctx context.Context, observations []int) (dense.Matrix[float64], error) {
	var zero dense.Matrix[float64]
	c, err := m.potentials(ctx, observations)
	if err != nil {
		return zero, err
	}
	a, z, err := c.forward(ctx)
	if err != nil {
		return zero, err
	}
	if math.IsInf(z, -1) {
		return zero, ErrImpossibleSequence
	}
	for i := 0; i < a.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		if _, err := mathx.NormalizeLogs(a.Row(i)); err != nil {
			return zero, err
		}
	}
	return a, nil
}

// Viterbi returns the most likely joint state path and its log joint probability.
func (m *HMM) Viterbi(ctx context.Context, observations []int) ([]int, float64, error) {
	c, err := m.potentials(ctx, observations)
	if err != nil {
		return nil, 0, err
	}
	return c.viterbi(ctx)
}

type BaumWelchOptions struct {
	MaxIterations          int
	Tolerance, Pseudocount float64
}
type HMMOptions struct {
	States, Symbols, Restarts int
	Seed                      int64
	BaumWelchOptions
}

func bwOptions(o BaumWelchOptions) (BaumWelchOptions, error) {
	if o.MaxIterations == 0 {
		o.MaxIterations = 100
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.MaxIterations < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || !check.Finite(o.Pseudocount) || o.Pseudocount < 0 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func dataCheck(ctx context.Context, data [][]int, symbols int) (int, error) {
	if len(data) == 0 {
		return 0, learning.ErrDimension
	}
	total := 0
	for _, s := range data {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if len(s) == 0 || len(s) > math.MaxInt-total {
			return 0, learning.ErrDimension
		}
		total += len(s)
		for _, v := range s {
			if v < 0 || v >= symbols {
				return 0, learning.ErrInvalidLabel
			}
		}
	}
	return total, nil
}

// normalizeCounts normalizes nonnegative finite counts by a scaled sum;
// states with no expected mass retain their previous distribution.
func normalizeCounts(v, prior []float64) error {
	mx := 0.
	for _, x := range v {
		if !check.Finite(x) || x < 0 {
			return learning.ErrNonFinite
		}
		mx = max(mx, x)
	}
	if mx == 0 {
		copy(v, prior)
		return nil
	}
	s := 0.
	for _, x := range v {
		s += x / mx
	}
	for i, x := range v {
		v[i] = (x / mx) / s
	}
	return nil
}
func expectation(ctx context.Context, m *HMM, data [][]int, pi []float64, tr, em dense.Matrix[float64]) (float64, error) {
	k := m.States()
	pair := make([]float64, k*k)
	total := 0.
	for _, s := range data {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		c, err := m.potentials(ctx, s)
		if err != nil {
			return 0, err
		}
		a, b, z, err := c.fb(ctx)
		if err != nil {
			return 0, err
		}
		total += z
		gamma, err := c.marginals(ctx, a, b)
		if err != nil {
			return 0, err
		}
		for j, v := range gamma.Row(0) {
			pi[j] += v
		}
		for i, sym := range s {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			for j, v := range gamma.Row(i) {
				em.Row(j)[sym] += v
			}
			if i < len(s)-1 {
				if err := c.pair(i, a, b, pair); err != nil {
					return 0, err
				}
				for j, v := range pair {
					tr.Data()[j] += v
				}
			}
		}
	}
	if !check.Finite(total) {
		return 0, learning.ErrNonFinite
	}
	return total, nil
}
func datasetLikelihood(ctx context.Context, m *HMM, data [][]int) (float64, error) {
	v := 0.
	for _, s := range data {
		z, err := m.LogLikelihood(ctx, s)
		if err != nil {
			return 0, err
		}
		if math.IsInf(z, -1) {
			return 0, ErrImpossibleSequence
		}
		v += z
	}
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}

// FitBaumWelch fits from an explicit initial model without mutating it.
// Pseudocount is added to each categorical count (zero=no smoothing).
// Sequences remain independent, including their initial-state distributions.
func FitBaumWelch(ctx context.Context, initial *HMM, data [][]int, o BaumWelchOptions) (*HMM, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if initial == nil || initial.States() == 0 {
		return nil, learning.ErrNotFitted
	}
	o, err := bwOptions(o)
	if err != nil {
		return nil, err
	}
	n, err := dataCheck(ctx, data, initial.Symbols())
	if err != nil {
		return nil, err
	}
	m := initial
	k, s := m.States(), m.Symbols()
	for it := 1; it <= o.MaxIterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pi := make([]float64, k)
		tr, _ := dense.Zeros[float64](k, k)
		em, _ := dense.Zeros[float64](k, s)
		for i := range pi {
			pi[i] = o.Pseudocount
		}
		for i := range tr.Data() {
			tr.Data()[i] = o.Pseudocount
		}
		for i := range em.Data() {
			em.Data()[i] = o.Pseudocount
		}
		prev, err := expectation(ctx, m, data, pi, tr, em)
		if err != nil {
			return nil, err
		}
		if err := normalizeCounts(pi, m.initial); err != nil {
			return nil, err
		}
		for j := 0; j < k; j++ {
			if err := normalizeCounts(tr.Row(j), m.transition.Row(j)); err != nil {
				return nil, err
			}
			if err := normalizeCounts(em.Row(j), m.emission.Row(j)); err != nil {
				return nil, err
			}
		}
		next, err := NewHMM(pi, tr, em)
		if err != nil {
			return nil, err
		}
		ll, err := datasetLikelihood(ctx, next, data)
		if err != nil {
			return nil, err
		}
		next.stats = HMMStats{it, math.Abs(ll-prev)/float64(n) <= o.Tolerance, ll}
		m = next
		if m.stats.Converged {
			return m, nil
		}
	}
	return m, learning.ErrNoConvergence
}

// FitHMM uses seeded random strictly positive distributions and selects the
// best observed-data likelihood among independent Baum-Welch restarts.
func FitHMM(ctx context.Context, data [][]int, o HMMOptions) (*HMM, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if o.States < 1 || o.Symbols < 1 || o.States > math.MaxInt/o.States || o.States > math.MaxInt/o.Symbols {
		return nil, learning.ErrInvalidOption
	}
	if o.Restarts == 0 {
		o.Restarts = 1
	}
	if o.Restarts < 1 {
		return nil, learning.ErrInvalidOption
	}
	if _, err := bwOptions(o.BaumWelchOptions); err != nil {
		return nil, err
	}
	if _, err := dataCheck(ctx, data, o.Symbols); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(o.Seed))
	var best *HMM
	fill := func(v []float64) {
		for i := range v {
			v[i] = .1 + rng.Float64()
		}
		_ = normalizeCounts(v, nil)
	}
	for r := 0; r < o.Restarts; r++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		pi := make([]float64, o.States)
		tr, _ := dense.Zeros[float64](o.States, o.States)
		em, _ := dense.Zeros[float64](o.States, o.Symbols)
		fill(pi)
		for j := range pi {
			fill(tr.Row(j))
			fill(em.Row(j))
		}
		initial, err := NewHMM(pi, tr, em)
		if err != nil {
			return nil, err
		}
		m, err := FitBaumWelch(ctx, initial, data, o.BaumWelchOptions)
		if err != nil && err != learning.ErrNoConvergence {
			return nil, err
		}
		if best == nil || m.stats.LogLikelihood > best.stats.LogLikelihood || m.stats.LogLikelihood == best.stats.LogLikelihood && m.stats.Converged {
			best = m
		}
	}
	if !best.stats.Converged {
		return best, learning.ErrNoConvergence
	}
	return best, nil
}

type hmmState struct {
	Initial              []float64
	Transition, Emission modelio.Matrix
	Stats                HMMStats
}

func (m *HMM) MarshalBinary() ([]byte, error) {
	if m == nil || m.States() == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("sequence.hmm", hmmState{m.initial, modelio.Pack(m.transition), modelio.Pack(m.emission), m.stats})
}
func (m *HMM) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s hmmState
	if err := modelio.Decode(b, "sequence.hmm", &s); err != nil {
		return err
	}
	a, err := s.Transition.Unpack()
	if err != nil {
		return err
	}
	e, err := s.Emission.Unpack()
	if err != nil {
		return err
	}
	if s.Stats.Iterations < 0 || s.Stats.Converged && s.Stats.Iterations == 0 || !check.Finite(s.Stats.LogLikelihood) {
		return learning.ErrInvalidOption
	}
	next, err := NewHMM(s.Initial, a, e)
	if err != nil {
		return err
	}
	next.stats = s.Stats
	*m = *next
	return nil
}
