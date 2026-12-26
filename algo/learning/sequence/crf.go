package sequence

import (
	"context"
	"math"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

// CRFParameters specifies a linear-chain conditional random field. Classes
// are sorted distinct labels. Weights row c scores features of state c;
// transitions row i,col j scores i→j. Bias, Start and End index classes.
type CRFParameters struct {
	Classes              []int
	Weights, Transitions dense.Matrix[float64]
	Bias, Start, End     []float64
}
type CRFStats struct {
	Iterations              int
	Converged               bool
	GradientNorm, Objective float64
}
type CRF struct {
	params CRFParameters
	stats  CRFStats
}

func NewCRF(p CRFParameters) (*CRF, error) {
	k := len(p.Classes)
	if !modelio.Classes(p.Classes) {
		return nil, learning.ErrInvalidLabel
	}
	if !p.Weights.Valid() || !p.Transitions.Valid() || p.Weights.Rows() != k || p.Transitions.Rows() != k || p.Transitions.Cols() != k {
		return nil, learning.ErrDimension
	}
	if !modelio.Vector(p.Bias, k) || !modelio.Vector(p.Start, k) || !modelio.Vector(p.End, k) {
		return nil, learning.ErrInvalidOption
	}
	if err := check.Matrix(p.Weights); err != nil {
		return nil, err
	}
	if err := check.Matrix(p.Transitions); err != nil {
		return nil, err
	}
	return &CRF{params: CRFParameters{slices.Clone(p.Classes), p.Weights.Clone(), p.Transitions.Clone(), slices.Clone(p.Bias), slices.Clone(p.Start), slices.Clone(p.End)}}, nil
}
func (m *CRF) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.params.Classes)
}
func (m *CRF) Parameters() CRFParameters {
	if m == nil {
		return CRFParameters{}
	}
	p := m.params
	return CRFParameters{slices.Clone(p.Classes), p.Weights.Clone(), p.Transitions.Clone(), slices.Clone(p.Bias), slices.Clone(p.Start), slices.Clone(p.End)}
}
func (m *CRF) Stats() CRFStats {
	if m == nil {
		return CRFStats{}
	}
	return m.stats
}
func (m *CRF) potentials(ctx context.Context, x dense.Matrix[float64]) (chain, error) {
	if err := check.Context(ctx); err != nil {
		return chain{}, err
	}
	if m == nil || !m.params.Weights.Valid() {
		return chain{}, learning.ErrNotFitted
	}
	p := m.params
	if err := check.Prediction(x, p.Weights.Cols()); err != nil {
		return chain{}, err
	}
	e, err := dense.Zeros[float64](x.Rows(), len(p.Classes))
	if err != nil {
		return chain{}, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return chain{}, err
		}
		r := x.Row(i)
		for c, b := range p.Bias {
			v := b
			for j, a := range r {
				v = math.FMA(a, p.Weights.At(c, j), v)
			}
			if !check.Finite(v) {
				return chain{}, learning.ErrNonFinite
			}
			e.Set(i, c, v)
		}
	}
	return chain{p.Start, p.End, p.Transitions, e}, nil
}
func encodeLabels(classes, y []int, n int) ([]int, error) {
	if len(y) != n {
		return nil, learning.ErrDimension
	}
	out := make([]int, n)
	for i, v := range y {
		j := sort.SearchInts(classes, v)
		if j == len(classes) || classes[j] != v {
			return nil, learning.ErrInvalidLabel
		}
		out[i] = j
	}
	return out, nil
}
func (c chain) pathScore(y []int) float64 {
	v := c.start[y[0]] + c.end[y[len(y)-1]]
	for i, j := range y {
		v += c.emission.At(i, j)
		if i > 0 {
			v += c.transition.At(y[i-1], j)
		}
	}
	return v
}
func (m *CRF) LogPartition(ctx context.Context, x dense.Matrix[float64]) (float64, error) {
	c, err := m.potentials(ctx, x)
	if err != nil {
		return 0, err
	}
	_, z, err := c.forward(ctx)
	return z, err
}
func (m *CRF) LogLikelihood(ctx context.Context, x dense.Matrix[float64], y []int) (float64, error) {
	c, err := m.potentials(ctx, x)
	if err != nil {
		return 0, err
	}
	labels, err := encodeLabels(m.params.Classes, y, x.Rows())
	if err != nil {
		return 0, err
	}
	_, z, err := c.forward(ctx)
	if err != nil {
		return 0, err
	}
	v := c.pathScore(labels) - z
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}

// Viterbi returns the most likely joint label sequence and its unnormalized
// log potential. LogLikelihood returns the corresponding normalized log probability.
func (m *CRF) Viterbi(ctx context.Context, x dense.Matrix[float64]) ([]int, float64, error) {
	c, err := m.potentials(ctx, x)
	if err != nil {
		return nil, 0, err
	}
	y, v, err := c.viterbi(ctx)
	if err != nil {
		return nil, 0, err
	}
	for i, j := range y {
		y[i] = m.params.Classes[j]
	}
	return y, v, nil
}
func (m *CRF) Predict(x dense.Matrix[float64]) ([]int, error) {
	y, _, err := m.Viterbi(context.Background(), x)
	return y, err
}

// PredictProba returns per-position marginal probabilities in Classes order;
// marginal argmax need not equal Viterbi's globally optimal label sequence.
func (m *CRF) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.PredictProbaContext(context.Background(), x)
}
func (m *CRF) PredictProbaContext(ctx context.Context, x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	var zero dense.Matrix[float64]
	c, err := m.potentials(ctx, x)
	if err != nil {
		return zero, err
	}
	a, b, _, err := c.fb(ctx)
	if err != nil {
		return zero, err
	}
	return c.marginals(ctx, a, b)
}

// CRFOptions fits regularized mean token negative conditional log likelihood.
// Defaults: L2=.01, MaxIterations=300, Tolerance=1e-6. All parameters are
// penalized; L2 makes otherwise nonidentifiable offsets well-conditioned.
type CRFOptions struct {
	L2, Tolerance float64
	MaxIterations int
}
type crfLayout struct{ k, p, bias, trans, start, end, size int }

func layout(k, p int) (crfLayout, error) {
	if k < 1 || p < 1 || p > math.MaxInt-k-3 || k > math.MaxInt/(p+k+3) {
		return crfLayout{}, learning.ErrDimension
	}
	b := k * p
	t := b + k
	s := t + k*k
	e := s + k
	return crfLayout{k, p, b, t, s, e, e + k}, nil
}
func (l crfLayout) model(w []float64, classes []int) (*CRF, error) {
	weights, err := dense.New(l.k, l.p, w[:l.bias])
	if err != nil {
		return nil, err
	}
	trans, err := dense.New(l.k, l.k, w[l.trans:l.start])
	if err != nil {
		return nil, err
	}
	return &CRF{params: CRFParameters{classes, weights, trans, w[l.bias:l.trans], w[l.start:l.end], w[l.end:l.size]}}, nil
}
func crfObjective(ctx context.Context, m *CRF, l crfLayout, x []dense.Matrix[float64], y [][]int, grad []float64) (float64, error) {
	clear(grad)
	total := 0.
	pair := make([]float64, l.k*l.k)
	for seq, q := range x {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		c, err := m.potentials(ctx, q)
		if err != nil {
			return 0, err
		}
		a, b, z, err := c.fb(ctx)
		if err != nil {
			return 0, err
		}
		labels := y[seq]
		total += z - c.pathScore(labels)
		probs, err := c.marginals(ctx, a, b)
		if err != nil {
			return 0, err
		}
		for i, t := range labels {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			for h, p := range probs.Row(i) {
				if h == t {
					p--
				}
				grad[l.bias+h] += p
				for j, v := range q.Row(i) {
					grad[h*l.p+j] = math.FMA(p, v, grad[h*l.p+j])
				}
				if i == 0 {
					grad[l.start+h] += p
				}
				if i == len(labels)-1 {
					grad[l.end+h] += p
				}
			}
			if i < len(labels)-1 {
				if err := c.pair(i, a, b, pair); err != nil {
					return 0, err
				}
				for j, v := range pair {
					grad[l.trans+j] += v
				}
				grad[l.trans+t*l.k+labels[i+1]]--
			}
		}
	}
	if !check.Finite(total) || check.Values(grad) != nil {
		return 0, learning.ErrNonFinite
	}
	return total, nil
}

// FitCRF fits emission, transition and boundary features jointly using exact
// forward-backward gradients and safeguarded full-batch gradient descent.
// Each matrix is one sequence; the corresponding label slice has one label
// per row. A finite model accompanies ErrNoConvergence on optimizer limit.
func FitCRF(ctx context.Context, x []dense.Matrix[float64], y [][]int, o CRFOptions) (*CRF, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if len(x) == 0 || len(x) != len(y) {
		return nil, learning.ErrDimension
	}
	if o.L2 == 0 {
		o.L2 = .01
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.MaxIterations == 0 {
		o.MaxIterations = 300
	}
	if !check.Finite(o.L2) || o.L2 <= 0 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 || o.MaxIterations < 1 {
		return nil, learning.ErrInvalidOption
	}
	p, n := x[0].Cols(), 0
	set := map[int]bool{}
	for i, q := range x {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := check.Matrix(q); err != nil {
			return nil, err
		}
		if q.Cols() != p || len(y[i]) != q.Rows() || q.Rows() > math.MaxInt-n {
			return nil, learning.ErrDimension
		}
		n += q.Rows()
		for _, v := range y[i] {
			set[v] = true
		}
	}
	classes := make([]int, 0, len(set))
	for c := range set {
		classes = append(classes, c)
	}
	slices.Sort(classes)
	if len(classes) < 2 {
		return nil, learning.ErrInvalidLabel
	}
	l, err := layout(len(classes), p)
	if err != nil {
		return nil, err
	}
	labels := make([][]int, len(y))
	for i, v := range y {
		labels[i], err = encodeLabels(classes, v, x[i].Rows())
		if err != nil {
			return nil, err
		}
	}
	w := make([]float64, l.size)
	objective := func(w, g []float64) float64 {
		m, err := l.model(w, classes)
		if err != nil {
			return math.Inf(1)
		}
		v, err := crfObjective(ctx, m, l, x, labels, g)
		if err != nil {
			return math.Inf(1)
		}
		v /= float64(n)
		for j, a := range w {
			v += .5 * o.L2 * a * a
			g[j] = g[j]/float64(n) + o.L2*a
		}
		return v
	}
	stats, optErr := mathx.MinimizeSmooth(ctx, w, o.MaxIterations, o.Tolerance, objective)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if optErr != nil && optErr != learning.ErrNoConvergence {
		return nil, optErr
	}
	g := make([]float64, l.size)
	v := objective(w, g)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !check.Finite(v) || check.Values(g) != nil {
		return nil, learning.ErrNonFinite
	}
	raw, err := l.model(w, classes)
	if err != nil {
		return nil, err
	}
	m, err := NewCRF(raw.params)
	if err != nil {
		return nil, err
	}
	m.stats = CRFStats{stats.Iterations, stats.Converged, stats.GradientNorm, v}
	return m, optErr
}

type crfState struct {
	Classes              []int
	Weights, Transitions modelio.Matrix
	Bias, Start, End     []float64
	Stats                CRFStats
}

func (m *CRF) MarshalBinary() ([]byte, error) {
	if m == nil || !m.params.Weights.Valid() {
		return nil, learning.ErrNotFitted
	}
	p := m.params
	return modelio.Encode("sequence.crf", crfState{p.Classes, modelio.Pack(p.Weights), modelio.Pack(p.Transitions), p.Bias, p.Start, p.End, m.stats})
}
func (m *CRF) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s crfState
	if err := modelio.Decode(b, "sequence.crf", &s); err != nil {
		return err
	}
	w, err := s.Weights.Unpack()
	if err != nil {
		return err
	}
	t, err := s.Transitions.Unpack()
	if err != nil {
		return err
	}
	if s.Stats.Iterations < 0 || !check.Finite(s.Stats.GradientNorm) || s.Stats.GradientNorm < 0 || !check.Finite(s.Stats.Objective) || s.Stats.Objective < -1e-8 {
		return learning.ErrInvalidOption
	}
	next, err := NewCRF(CRFParameters{s.Classes, w, t, s.Bias, s.Start, s.End})
	if err != nil {
		return err
	}
	next.stats = s.Stats
	*m = *next
	return nil
}
