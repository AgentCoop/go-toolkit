package clustering

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/ds/matrix/dense"
)

const Noise = -1

// DBSCANOptions uses an inclusive epsilon radius and counts the point
// itself in MinSamples (default 5). Epsilon=0 groups exact duplicates.
type DBSCANOptions struct {
	Epsilon    float64
	MinSamples int
	Metric     neighbors.Metric
}
type DBSCAN struct {
	features, clusters  int
	opts                DBSCANOptions
	labels, coreIndices []int
	cores               dense.Matrix[float64]
}

func (m *DBSCAN) Labels() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.labels)
}
func (m *DBSCAN) ClusterCount() int {
	if m == nil {
		return 0
	}
	return m.clusters
}
func (m *DBSCAN) CoreIndices() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.coreIndices)
}
func (m *DBSCAN) CoreSamples() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.cores.Clone()
}
func dbscanOptions(o DBSCANOptions) (DBSCANOptions, error) {
	if o.MinSamples == 0 {
		o.MinSamples = 5
	}
	if !check.Finite(o.Epsilon) || o.Epsilon < 0 || o.MinSamples < 1 || o.Metric > neighbors.Manhattan {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

// FitDBSCAN performs exact density reachability with deterministic row-order
// expansion. Border points shared by clusters join the first discovered
// cluster. Neighborhoods are computed on demand (O(N²P) time, O(N) scratch).
func FitDBSCAN(ctx context.Context, x dense.Matrix[float64], o DBSCANOptions) (*DBSCAN, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	o, err := dbscanOptions(o)
	if err != nil {
		return nil, err
	}
	n := x.Rows()
	labels := make([]int, n)
	for i := range labels {
		labels[i] = Noise
	}
	visited, core, queued := make([]bool, n), make([]bool, n), make([]bool, n)
	region := func(i int, buf []int) ([]int, error) {
		buf = buf[:0]
		for j := 0; j < n; j++ {
			if j%256 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			d := mathx.Distance(x.Row(i), x.Row(j), o.Metric == neighbors.Manhattan)
			if !check.Finite(d) {
				return nil, learning.ErrNonFinite
			}
			if d <= o.Epsilon {
				buf = append(buf, j)
			}
		}
		return buf, nil
	}
	clusters := 0
	var buf, queue []int
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if visited[i] {
			continue
		}
		visited[i] = true
		buf, err = region(i, buf)
		if err != nil {
			return nil, err
		}
		if len(buf) < o.MinSamples {
			continue
		}
		core[i] = true
		labels[i] = clusters
		queue = queue[:0]
		appendRegion := func(v []int) {
			for _, j := range v {
				if !queued[j] && labels[j] == Noise {
					queued[j] = true
					queue = append(queue, j)
				}
			}
		}
		appendRegion(buf)
		for head := 0; head < len(queue); head++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			j := queue[head]
			if !visited[j] {
				visited[j] = true
				buf, err = region(j, buf)
				if err != nil {
					return nil, err
				}
				if len(buf) >= o.MinSamples {
					core[j] = true
					appendRegion(buf)
				}
			}
			if labels[j] == Noise {
				labels[j] = clusters
			}
		}
		for _, j := range queue {
			queued[j] = false
		}
		clusters++
	}
	idx := []int{}
	for i, v := range core {
		if v {
			idx = append(idx, i)
		}
	}
	var samples dense.Matrix[float64]
	if len(idx) > 0 {
		samples, err = dense.Zeros[float64](len(idx), x.Cols())
		if err != nil {
			return nil, learning.ErrDimension
		}
		for i, j := range idx {
			copy(samples.Row(i), x.Row(j))
		}
	}
	return &DBSCAN{x.Cols(), clusters, o, labels, idx, samples}, nil
}

// Predict is a novelty-assignment extension: assign to the nearest fitted
// core sample within epsilon, or Noise. This does not refit clusters and
// may differ from training Labels for ambiguous border points.
func (m *DBSCAN) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		out[i] = Noise
		best := math.Inf(1)
		for j, k := range m.coreIndices {
			d := mathx.Distance(x.Row(i), m.cores.Row(j), m.opts.Metric == neighbors.Manhattan)
			if !check.Finite(d) {
				return nil, learning.ErrNonFinite
			}
			if d <= m.opts.Epsilon && d < best {
				best = d
				out[i] = m.labels[k]
			}
		}
	}
	return out, nil
}

type dbscanState struct {
	Features, Clusters  int
	Options             DBSCANOptions
	Labels, CoreIndices []int
	Cores               modelio.Matrix
}

func (m *DBSCAN) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("clustering.dbscan", dbscanState{m.features, m.clusters, m.opts, m.labels, m.coreIndices, modelio.Pack(m.cores)})
}
func (m *DBSCAN) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s dbscanState
	if err := modelio.Decode(b, "clustering.dbscan", &s); err != nil {
		return err
	}
	o, err := dbscanOptions(s.Options)
	if err != nil || o != s.Options || s.Features < 1 || len(s.Labels) == 0 || s.Clusters < 0 || s.Clusters > len(s.Labels) || len(s.CoreIndices) > len(s.Labels) {
		return learning.ErrInvalidOption
	}
	seen := make([]bool, s.Clusters)
	for _, v := range s.Labels {
		if v < Noise || v >= s.Clusters {
			return learning.ErrInvalidLabel
		}
	}
	last := -1
	var cores dense.Matrix[float64]
	if len(s.CoreIndices) > 0 {
		cores, err = s.Cores.Unpack()
		if err != nil {
			return err
		}
		if cores.Rows() != len(s.CoreIndices) || cores.Cols() != s.Features {
			return learning.ErrDimension
		}
	} else if s.Cores.Rows != 0 || s.Cores.Cols != 0 || len(s.Cores.Values) != 0 {
		return learning.ErrDimension
	}
	for _, i := range s.CoreIndices {
		if i <= last || i >= len(s.Labels) || s.Labels[i] < 0 {
			return learning.ErrInvalidOption
		}
		seen[s.Labels[i]] = true
		last = i
	}
	for _, v := range seen {
		if !v {
			return learning.ErrInvalidOption
		}
	}
	*m = DBSCAN{s.Features, s.Clusters, o, s.Labels, s.CoreIndices, cores}
	return nil
}
