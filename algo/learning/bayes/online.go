package bayes

import (
	"context"
	"math"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/internal/rowset"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

// OnlineClassifier owns class counts and sufficient statistics rather than
// retaining training rows. Declare all classes at construction; a batch can
// omit any class. Updates are transactional. Unseen classes have zero prior
// until observed. Updates and concurrent inference require external exclusion.
type OnlineClassifier struct {
	kind                      kind
	classes                   []int
	counts                    []uint64
	seen                      uint64
	floor, alpha              float64
	first, second             dense.Matrix[float64] // means/M2 or feature counts/zero
	prior, baseline           []float64
	fittedFirst, fittedSecond dense.Matrix[float64]
}

func newOnline(features int, classes []int, k kind, floor, alpha float64) (*OnlineClassifier, error) {
	if features < 1 || len(classes) == 0 {
		return nil, learning.ErrDimension
	}
	c := slices.Clone(classes)
	slices.Sort(c)
	if !modelio.Classes(c) {
		return nil, learning.ErrInvalidLabel
	}
	if k == gaussian {
		if floor == 0 {
			floor = 1e-9
		}
		if !check.Finite(floor) || floor <= 0 || alpha != 0 {
			return nil, learning.ErrInvalidOption
		}
	} else {
		if alpha == 0 {
			alpha = 1
		}
		if !check.Finite(alpha) || alpha <= 0 || floor != 0 {
			return nil, learning.ErrInvalidOption
		}
	}
	a, err := dense.Zeros[float64](len(c), features)
	if err != nil {
		return nil, learning.ErrDimension
	}
	b, err := dense.Zeros[float64](len(c), features)
	if err != nil {
		return nil, learning.ErrDimension
	}
	m := &OnlineClassifier{kind: k, classes: c, counts: make([]uint64, len(c)), floor: floor, alpha: alpha, first: a, second: b}
	if err := m.rebuild(); err != nil {
		return nil, err
	}
	return m, nil
}
func NewOnlineGaussian(features int, classes []int, o GaussianOptions) (*OnlineClassifier, error) {
	return newOnline(features, classes, gaussian, o.VarianceFloor, 0)
}
func NewOnlineMultinomial(features int, classes []int, o CountOptions) (*OnlineClassifier, error) {
	return newOnline(features, classes, multinomial, 0, o.Alpha)
}
func NewOnlineBernoulli(features int, classes []int, o CountOptions) (*OnlineClassifier, error) {
	return newOnline(features, classes, bernoulli, 0, o.Alpha)
}
func (m *OnlineClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *OnlineClassifier) ClassCounts() []uint64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.counts)
}
func (m *OnlineClassifier) SamplesSeen() uint64 {
	if m == nil {
		return 0
	}
	return m.seen
}

// rebuild prepares fitted log distributions once per partial fit/restore.
// Bernoulli scores start with the log likelihood of an all-zero row.
func (m *OnlineClassifier) rebuild() error {
	c, p := m.first.Rows(), m.first.Cols()
	a, err := dense.Zeros[float64](c, p)
	if err != nil {
		return learning.ErrDimension
	}
	b, err := dense.Zeros[float64](c, p)
	if err != nil {
		return learning.ErrDimension
	}
	prior, baseline := make([]float64, c), make([]float64, c)
	for i, count := range m.counts {
		if count == 0 {
			prior[i] = math.Inf(-1)
			continue
		}
		prior[i] = math.Log(float64(count) / float64(m.seen))
		switch m.kind {
		case gaussian:
			copy(a.Row(i), m.first.Row(i))
			for j, v := range m.second.Row(i) {
				b.Set(i, j, max(m.floor, v/float64(count)))
			}
		case multinomial:
			denom := m.alpha * float64(p)
			for _, v := range m.first.Row(i) {
				denom += v
			}
			if !check.Finite(denom) || denom <= 0 {
				return learning.ErrNonFinite
			}
			for j, v := range m.first.Row(i) {
				a.Set(i, j, math.Log(v+m.alpha)-math.Log(denom))
			}
		case bernoulli:
			denom := float64(count) + 2*m.alpha
			if !check.Finite(denom) {
				return learning.ErrNonFinite
			}
			for j, v := range m.first.Row(i) {
				present, absent := math.Log(v+m.alpha)-math.Log(denom), math.Log(float64(count)-v+m.alpha)-math.Log(denom)
				baseline[i] += absent
				a.Set(i, j, present-absent)
			}
		default:
			return learning.ErrInvalidOption
		}
	}
	if err := check.Values(a.Data()); err != nil {
		return err
	}
	if err := check.Values(b.Data()); err != nil {
		return err
	}
	if err := check.Values(baseline); err != nil {
		return err
	}
	m.prior, m.baseline, m.fittedFirst, m.fittedSecond = prior, baseline, a, b
	return nil
}
func (m *OnlineClassifier) PartialFit(ctx context.Context, x dense.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Dense(x), y)
}

// PartialFitSparse does not densify CSR. Gaussian must visit implicit zeros
// to update every feature mean; multinomial and Bernoulli visit nonzeros.
func (m *OnlineClassifier) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Sparse(x), y)
}
func (m *OnlineClassifier) partial(ctx context.Context, x rowset.Rows, y []int) error {
	if m == nil || !m.first.Valid() {
		return learning.ErrNotFitted
	}
	if err := x.Validate(ctx, m.first.Cols()); err != nil {
		return err
	}
	if len(y) != x.Rows() {
		return learning.ErrDimension
	}
	if uint64(x.Rows()) > math.MaxUint64-m.seen {
		return learning.ErrInvalidOption
	}
	next := *m
	next.first = m.first.Clone()
	next.second = m.second.Clone()
	next.counts = slices.Clone(m.counts)
	for i, label := range y {
		if err := ctx.Err(); err != nil {
			return err
		}
		c := sort.SearchInts(m.classes, label)
		if c == len(m.classes) || m.classes[c] != label {
			return learning.ErrInvalidLabel
		}
		next.counts[c]++
		next.seen++
		n := float64(next.counts[c])
		a, b := next.first.Row(c), next.second.Row(c)
		valid := true
		if m.kind == gaussian {
			x.All(i, func(j int, v float64) {
				d := v - a[j]
				a[j] += d / n
				b[j] = math.FMA(d, v-a[j], b[j])
				if !check.Finite(a[j]) || !check.Finite(b[j]) || b[j] < 0 {
					valid = false
				}
			})
			if !valid {
				return learning.ErrNonFinite
			}
		} else {
			x.Each(i, func(j int, v float64) {
				if v < 0 || m.kind == bernoulli && v != 1 {
					valid = false
				}
				a[j] += v
			})
			if !valid {
				return learning.ErrInvalidOption
			}
		}
	}
	if err := check.Matrix(next.first); err != nil {
		return err
	}
	if err := check.Matrix(next.second); err != nil {
		return err
	}
	if err := next.rebuild(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	*m = next
	return nil
}
func (m *OnlineClassifier) probabilities(x rowset.Rows) (dense.Matrix[float64], error) {
	var z dense.Matrix[float64]
	if m == nil || m.seen == 0 {
		return z, learning.ErrNotFitted
	}
	if err := x.Validate(context.Background(), m.first.Cols()); err != nil {
		return z, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.classes))
	if err != nil {
		return z, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		if m.kind != gaussian {
			valid := true
			x.Each(i, func(_ int, v float64) {
				if v < 0 || m.kind == bernoulli && v != 1 {
					valid = false
				}
			})
			if !valid {
				return z, learning.ErrInvalidOption
			}
		}
		for c, count := range m.counts {
			lp := m.prior[c]
			if count == 0 {
				out.Set(i, c, lp)
				continue
			}
			a, b := m.fittedFirst.Row(c), m.fittedSecond.Row(c)
			switch m.kind {
			case gaussian:
				x.All(i, func(j int, v float64) {
					sd := math.Sqrt(b[j])
					d := v - a[j]
					if math.IsInf(d, 0) {
						d = v/sd - a[j]/sd
					} else {
						d /= sd
					}
					lp -= .5 * (math.Log(2*math.Pi) + math.Log(b[j]) + d*d)
				})
			default:
				lp = x.Dot(i, a, 1, lp+m.baseline[c])
			}
			out.Set(i, c, lp)
		}
		if _, err := mathx.NormalizeLogs(out.Row(i)); err != nil {
			return z, err
		}
	}
	return out, nil
}
func (m *OnlineClassifier) PredictProba(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.probabilities(rowset.Dense(x))
}
func (m *OnlineClassifier) PredictProbaSparse(x *csr.Matrix[float64]) (dense.Matrix[float64], error) {
	return m.probabilities(rowset.Sparse(x))
}
func (m *OnlineClassifier) predict(x rowset.Rows) ([]int, error) {
	p, err := m.probabilities(x)
	if err != nil {
		return nil, err
	}
	y := make([]int, p.Rows())
	for i := range y {
		y[i] = m.classes[mathx.Argmax(p.Row(i))]
	}
	return y, nil
}
func (m *OnlineClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	return m.predict(rowset.Dense(x))
}
func (m *OnlineClassifier) PredictSparse(x *csr.Matrix[float64]) ([]int, error) {
	return m.predict(rowset.Sparse(x))
}

type onlineBayesState struct {
	Kind          kind
	Classes       []int
	Counts        []uint64
	Seen          uint64
	Floor, Alpha  float64
	First, Second modelio.Matrix
}

func (m *OnlineClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || !m.first.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("bayes.online", onlineBayesState{m.kind, m.classes, m.counts, m.seen, m.floor, m.alpha, modelio.Pack(m.first), modelio.Pack(m.second)})
}
func (m *OnlineClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s onlineBayesState
	if err := modelio.Decode(b, "bayes.online", &s); err != nil {
		return err
	}
	a, err := s.First.Unpack()
	if err != nil {
		return err
	}
	v, err := s.Second.Unpack()
	if err != nil {
		return err
	}
	if s.Kind > bernoulli || !modelio.Classes(s.Classes) || len(s.Classes) != len(s.Counts) || a.Rows() != len(s.Classes) || v.Rows() != a.Rows() || v.Cols() != a.Cols() {
		return learning.ErrInvalidOption
	}
	next, err := newOnline(a.Cols(), s.Classes, s.Kind, s.Floor, s.Alpha)
	if err != nil || next.floor != s.Floor || next.alpha != s.Alpha {
		return learning.ErrInvalidOption
	}
	total := uint64(0)
	for c, n := range s.Counts {
		if math.MaxUint64-total < n {
			return learning.ErrInvalidOption
		}
		total += n
		for j, x := range a.Row(c) {
			m2 := v.At(c, j)
			if n == 0 && (x != 0 || m2 != 0) || m2 < 0 || s.Kind != gaussian && (x < 0 || m2 != 0) || s.Kind == bernoulli && x > float64(n) || s.Kind == gaussian && n <= 1 && m2 != 0 {
				return learning.ErrInvalidOption
			}
		}
	}
	if total != s.Seen {
		return learning.ErrInvalidOption
	}
	next.first, next.second, next.counts, next.seen = a, v, s.Counts, s.Seen
	if err := next.rebuild(); err != nil {
		return err
	}
	*m = *next
	return nil
}
