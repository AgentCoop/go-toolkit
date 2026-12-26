package anomaly

import (
	"context"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/ds/matrix/dense"
)

// LOFOptions defines exact k-neighborhood density ratios. DistanceFloor
// (default 1e-12 in distance units) makes duplicate-point densities finite.
// K defaults to min(20,n-1). Zero contamination uses threshold 1.5.
type LOFOptions struct {
	K                            int
	Metric                       neighbors.Metric
	Contamination, DistanceFloor float64
}
type LOF struct {
	x                      dense.Matrix[float64]
	opts                   LOFOptions
	kdist, reach, training []float64
	limit                  float64
}

func (m *LOF) Threshold() float64 {
	if m == nil {
		return 0
	}
	return m.limit
}
func (m *LOF) TrainingScores() []float64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.training)
}
func (m *LOF) TrainingLabels() []int {
	if m == nil || !m.x.Valid() {
		return nil
	}
	return labels(m.training, m.limit)
}
func lofOptions(o LOFOptions, n int) (LOFOptions, error) {
	if o.K == 0 {
		o.K = min(20, n-1)
	}
	if o.DistanceFloor == 0 {
		o.DistanceFloor = 1e-12
	}
	if o.K < 1 || o.K >= n || o.Metric > neighbors.Manhattan || !validContamination(o.Contamination) || !check.Finite(o.DistanceFloor) || o.DistanceFloor <= 0 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

type lofNeighbor struct {
	idx  int
	dist float64
}

func (m *LOF) neighborhood(ctx context.Context, row []float64, exclude int, buf []lofNeighbor) ([]lofNeighbor, error) {
	buf = buf[:0]
	for i := 0; i < m.x.Rows(); i++ {
		if i == exclude {
			continue
		}
		if i%256 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		d := mathx.Distance(row, m.x.Row(i), m.opts.Metric == neighbors.Manhattan)
		if !check.Finite(d) {
			return nil, learning.ErrNonFinite
		}
		buf = append(buf, lofNeighbor{i, d})
	}
	slices.SortFunc(buf, func(a, b lofNeighbor) int {
		if a.dist < b.dist {
			return -1
		}
		if a.dist > b.dist {
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})
	end := m.opts.K
	d := buf[end-1].dist
	for end < len(buf) && buf[end].dist == d {
		end++
	}
	return buf[:end], nil
}
func (m *LOF) meanReach(n []lofNeighbor) float64 {
	v := 0.
	for _, a := range n {
		v += max(a.dist, m.kdist[a.idx]) / float64(len(n))
	}
	return max(v, m.opts.DistanceFloor)
}
func (m *LOF) ratio(n []lofNeighbor, r float64) (float64, error) {
	v := 0.
	for _, a := range n {
		v += (r / float64(len(n))) / m.reach[a.idx]
	}
	if !check.Finite(v) {
		return 0, learning.ErrNonFinite
	}
	return v, nil
}

// FitLOF computes exact Local Outlier Factors with all kth-distance ties
// included and self excluded. Three passes avoid quadratic neighbor storage.
func FitLOF(ctx context.Context, x dense.Matrix[float64], o LOFOptions) (*LOF, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	n := x.Rows()
	if n < 2 {
		return nil, learning.ErrDimension
	}
	o, err := lofOptions(o, n)
	if err != nil {
		return nil, err
	}
	m := &LOF{x.Clone(), o, make([]float64, n), make([]float64, n), make([]float64, n), 1.5}
	buf := make([]lofNeighbor, 0, n)
	for pass := 0; pass < 3; pass++ {
		for i := 0; i < n; i++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			nb, err := m.neighborhood(ctx, x.Row(i), i, buf)
			if err != nil {
				return nil, err
			}
			switch pass {
			case 0:
				m.kdist[i] = nb[o.K-1].dist
			case 1:
				m.reach[i] = m.meanReach(nb)
				if !check.Finite(m.reach[i]) {
					return nil, learning.ErrNonFinite
				}
			case 2:
				m.training[i], err = m.ratio(nb, m.reach[i])
				if err != nil {
					return nil, err
				}
			}
		}
	}
	m.limit = threshold(m.training, o.Contamination, 1.5)
	return m, nil
}

// ScoreSamples performs novelty detection: each query uses the fitted training
// set (including an identical training row). Use TrainingScores for fit scores.
func (m *LOF) ScoreSamples(x dense.Matrix[float64]) ([]float64, error) {
	return m.ScoreSamplesContext(context.Background(), x)
}
func (m *LOF) ScoreSamplesContext(ctx context.Context, x dense.Matrix[float64]) ([]float64, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if m == nil || !m.x.Valid() {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.x.Cols()); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	buf := make([]lofNeighbor, 0, m.x.Rows())
	for i := range out {
		nb, err := m.neighborhood(ctx, x.Row(i), -1, buf)
		if err != nil {
			return nil, err
		}
		out[i], err = m.ratio(nb, m.meanReach(nb))
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
func (m *LOF) Predict(x dense.Matrix[float64]) ([]int, error) {
	s, err := m.ScoreSamples(x)
	if err != nil {
		return nil, err
	}
	return labels(s, m.limit), nil
}

type lofState struct {
	X                          modelio.Matrix
	Options                    LOFOptions
	KDistance, Reach, Training []float64
	Threshold                  float64
}

func (m *LOF) MarshalBinary() ([]byte, error) {
	if m == nil || !m.x.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("anomaly.lof", lofState{modelio.Pack(m.x), m.opts, m.kdist, m.reach, m.training, m.limit})
}
func (m *LOF) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s lofState
	if err := modelio.Decode(b, "anomaly.lof", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	o, err := lofOptions(s.Options, x.Rows())
	if err != nil || o != s.Options || !modelio.Vector(s.KDistance, x.Rows()) || !modelio.Positive(s.Reach, x.Rows()) || !modelio.Vector(s.Training, x.Rows()) || validThreshold(s.Threshold) != nil {
		return learning.ErrInvalidOption
	}
	for i, v := range s.KDistance {
		if v < 0 || s.Reach[i] < o.DistanceFloor || s.Training[i] < 0 {
			return learning.ErrInvalidOption
		}
	}
	*m = LOF{x, o, s.KDistance, s.Reach, s.Training, s.Threshold}
	return nil
}
