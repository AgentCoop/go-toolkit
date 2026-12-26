package svm

import (
	"context"
	"encoding/json"
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
)

// MulticlassClassifier fits one binary C-SVM per unordered class pair.
// Pair order is lexicographic in Classes order. Voting ties select the
// smallest label. Margins and votes are not calibrated probabilities.
type MulticlassClassifier struct {
	features int
	classes  []int
	pairs    []*Classifier
}

func (m *MulticlassClassifier) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *MulticlassClassifier) PairCount() int {
	if m == nil {
		return 0
	}
	return len(m.pairs)
}
func (m *MulticlassClassifier) Stats() []Stats {
	if m == nil {
		return nil
	}
	out := make([]Stats, len(m.pairs))
	for i, p := range m.pairs {
		out[i] = p.Stats()
	}
	return out
}

// FitMulticlassClassifier trains native one-vs-one linear or RBF kernel SVMs.
// A usable aggregate model and ErrNoConvergence may be returned when one or
// more binary optimizations reach their iteration limit.
func FitMulticlassClassifier(ctx context.Context, x dense.Matrix[float64], labels []int, o Options) (*MulticlassClassifier, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	classes, y, err := check.Classes(x, labels)
	if err != nil {
		return nil, err
	}
	k := len(classes)
	if k < 2 {
		return nil, learning.ErrInvalidLabel
	}
	if k > math.MaxInt/(k-1) {
		return nil, learning.ErrDimension
	}
	groups := make([][]int, k)
	for i, c := range y {
		groups[c] = append(groups[c], i)
	}
	m := &MulticlassClassifier{x.Cols(), classes, make([]*Classifier, 0, k*(k-1)/2)}
	converged := true
	for i := 0; i < k; i++ {
		for j := i + 1; j < k; j++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			indices := append(slices.Clone(groups[i]), groups[j]...)
			a, err := data.SelectRows(x, indices)
			if err != nil {
				return nil, err
			}
			b, err := data.Select(labels, indices)
			if err != nil {
				return nil, err
			}
			p, err := FitClassifier(ctx, a, b, o)
			if err != nil {
				if !errors.Is(err, learning.ErrNoConvergence) || p == nil {
					return nil, err
				}
				converged = false
			}
			m.pairs = append(m.pairs, p)
		}
	}
	if !converged {
		return m, learning.ErrNoConvergence
	}
	return m, nil
}

// Votes returns an integer vote matrix in Classes column order.
func (m *MulticlassClassifier) Votes(x dense.Matrix[float64]) (dense.Matrix[int], error) {
	if m == nil || len(m.pairs) == 0 {
		return dense.Matrix[int]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return dense.Matrix[int]{}, err
	}
	out, err := dense.Zeros[int](x.Rows(), len(m.classes))
	if err != nil {
		return out, learning.ErrDimension
	}
	pair := 0
	for i := 0; i < len(m.classes); i++ {
		for j := i + 1; j < len(m.classes); j++ {
			margins, err := m.pairs[pair].DecisionFunction(x)
			if err != nil {
				return dense.Matrix[int]{}, err
			}
			pair++
			for r, v := range margins {
				c := i
				if v >= 0 {
					c = j
				}
				out.Row(r)[c]++
			}
		}
	}
	return out, nil
}
func (m *MulticlassClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	v, err := m.Votes(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		best := 0
		for j, c := range v.Row(i) {
			if c > v.At(i, best) {
				best = j
			}
		}
		out[i] = m.classes[best]
	}
	return out, nil
}

type multiclassState struct {
	Features int
	Classes  []int
	Pairs    []json.RawMessage
}

func (m *MulticlassClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.pairs) == 0 {
		return nil, learning.ErrNotFitted
	}
	p := make([]json.RawMessage, len(m.pairs))
	for i, v := range m.pairs {
		b, err := v.MarshalBinary()
		if err != nil {
			return nil, err
		}
		p[i] = b
	}
	return modelio.Encode("svm.multiclass", multiclassState{m.features, m.classes, p})
}
func (m *MulticlassClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s multiclassState
	if err := modelio.Decode(b, "svm.multiclass", &s); err != nil {
		return err
	}
	k := len(s.Classes)
	if s.Features < 1 || k < 2 || !modelio.Classes(s.Classes) || k > math.MaxInt/(k-1) || len(s.Pairs) != k*(k-1)/2 {
		return learning.ErrInvalidOption
	}
	p := make([]*Classifier, len(s.Pairs))
	n := 0
	for i := 0; i < k; i++ {
		for j := i + 1; j < k; j++ {
			v := new(Classifier)
			if err := v.UnmarshalBinary(s.Pairs[n]); err != nil {
				return err
			}
			if v.features != s.Features || v.classes[0] != s.Classes[i] || v.classes[1] != s.Classes[j] {
				return learning.ErrInvalidOption
			}
			p[n] = v
			n++
		}
	}
	*m = MulticlassClassifier{s.Features, s.Classes, p}
	return nil
}
