package metric

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
	"sort"
)

// MulticlassConfusion stores rows=true classes, columns=predicted classes.
// Classes are the sorted union of actual and predicted labels.
type MulticlassConfusion struct {
	classes []int
	counts  dense.Matrix[int]
}

func ConfusionMatrix(actual, predicted []int) (*MulticlassConfusion, error) {
	if len(actual) == 0 || len(actual) != len(predicted) {
		return nil, learning.ErrDimension
	}
	classes := append(slices.Clone(actual), predicted...)
	slices.Sort(classes)
	classes = slices.Compact(classes)
	m, err := dense.Zeros[int](len(classes), len(classes))
	if err != nil {
		return nil, learning.ErrDimension
	}
	for i, a := range actual {
		r, c := sort.SearchInts(classes, a), sort.SearchInts(classes, predicted[i])
		m.Set(r, c, m.At(r, c)+1)
	}
	return &MulticlassConfusion{classes, m}, nil
}
func (m *MulticlassConfusion) Classes() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.classes)
}
func (m *MulticlassConfusion) Counts() dense.Matrix[int] {
	if m == nil {
		return dense.Matrix[int]{}
	}
	return m.counts.Clone()
}

type Average uint8

const (
	Macro Average = iota
	Micro
	Weighted
)

type ClassificationScores struct {
	Precision, Recall, F1 float64
	Support               int
}

// Scores calculates one-vs-rest per-class scores in Classes order. Undefined
// precision and recall are zero, as for BinaryConfusion.
func (m *MulticlassConfusion) Scores() []ClassificationScores {
	if m == nil {
		return nil
	}
	out := make([]ClassificationScores, len(m.classes))
	for i := range out {
		var pos, actual int
		for j := range out {
			pos += m.counts.At(j, i)
			actual += m.counts.At(i, j)
		}
		tp := float64(m.counts.At(i, i))
		out[i] = ClassificationScores{ratio(tp, float64(pos)), ratio(tp, float64(actual)), ratio(2*tp, float64(pos)+float64(actual)), actual}
	}
	return out
}
func (m *MulticlassConfusion) Average(kind Average) (ClassificationScores, error) {
	if m == nil || len(m.classes) == 0 {
		return ClassificationScores{}, learning.ErrNotFitted
	}
	if kind > Weighted {
		return ClassificationScores{}, learning.ErrInvalidOption
	}
	scores := m.Scores()
	var out ClassificationScores
	var correct int
	for i, s := range scores {
		out.Support += s.Support
		correct += m.counts.At(i, i)
	}
	if kind == Micro {
		v := ratio(float64(correct), float64(out.Support))
		return ClassificationScores{v, v, v, out.Support}, nil
	}
	for _, s := range scores {
		w := 1 / float64(len(scores))
		if kind == Weighted {
			w = float64(s.Support) / float64(out.Support)
		}
		out.Precision += w * s.Precision
		out.Recall += w * s.Recall
		out.F1 += w * s.F1
	}
	return out, nil
}

// LogLoss computes multiclass categorical negative log likelihood. Classes
// specify probability column order; probabilities must sum to one per row.
// Zero true-class probability is clipped to 1e-15.
func LogLoss(labels, classes []int, prob dense.Matrix[float64]) (float64, error) {
	if !prob.Valid() || len(labels) != prob.Rows() || len(classes) != prob.Cols() {
		return 0, learning.ErrDimension
	}
	if err := check.Matrix(prob); err != nil {
		return 0, err
	}
	idx := map[int]int{}
	for i, c := range classes {
		if _, ok := idx[c]; ok {
			return 0, learning.ErrInvalidLabel
		}
		idx[c] = i
	}
	var sum float64
	for i, y := range labels {
		j, ok := idx[y]
		if !ok {
			return 0, learning.ErrInvalidLabel
		}
		var s float64
		for _, p := range prob.Row(i) {
			if p < 0 || p > 1 {
				return 0, learning.ErrInvalidOption
			}
			s += p
		}
		if math.Abs(s-1) > 1e-9 {
			return 0, learning.ErrInvalidOption
		}
		sum -= math.Log(max(1e-15, prob.At(i, j))) / float64(len(labels))
	}
	return sum, nil
}

// PrecisionRecallPoint is the operating point for scores >= Threshold.
// The initial point has Threshold=+Inf, Recall=0, Precision=1.
type PrecisionRecallPoint struct{ Threshold, Precision, Recall float64 }

func PrecisionRecallCurve(labels []int, scores []float64) ([]PrecisionRecallPoint, error) {
	if len(labels) == 0 || len(labels) != len(scores) {
		return nil, learning.ErrDimension
	}
	if err := check.Values(scores); err != nil {
		return nil, err
	}
	idx := make([]int, len(labels))
	pos := 0
	for i, y := range labels {
		if y != 0 && y != 1 {
			return nil, learning.ErrInvalidLabel
		}
		pos += y
		idx[i] = i
	}
	if pos == 0 {
		return nil, learning.ErrInvalidLabel
	}
	sort.SliceStable(idx, func(i, j int) bool { return scores[idx[i]] > scores[idx[j]] })
	out := []PrecisionRecallPoint{{math.Inf(1), 1, 0}}
	tp := 0
	for i := 0; i < len(idx); {
		j := i
		for j < len(idx) && scores[idx[j]] == scores[idx[i]] {
			tp += labels[idx[j]]
			j++
		}
		out = append(out, PrecisionRecallPoint{scores[idx[i]], float64(tp) / float64(j), float64(tp) / float64(pos)})
		i = j
	}
	return out, nil
}

// PRAUC integrates the precision-recall curve with trapezoids.
func PRAUC(labels []int, scores []float64) (float64, error) {
	c, err := PrecisionRecallCurve(labels, scores)
	if err != nil {
		return 0, err
	}
	v := 0.
	for i := 1; i < len(c); i++ {
		v += (c[i].Recall - c[i-1].Recall) * (c[i].Precision + c[i-1].Precision) / 2
	}
	return v, nil
}

// AveragePrecision is the recall-weighted sum of precision (step integral).
func AveragePrecision(labels []int, scores []float64) (float64, error) {
	c, err := PrecisionRecallCurve(labels, scores)
	if err != nil {
		return 0, err
	}
	v := 0.
	for i := 1; i < len(c); i++ {
		v += (c[i].Recall - c[i-1].Recall) * c[i].Precision
	}
	return v, nil
}
