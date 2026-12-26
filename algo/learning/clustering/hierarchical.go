package clustering

import (
	"context"
	"math"
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/mathx"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/ds/heap"
	"go-toolkit/ds/matrix/dense"
)

type Linkage uint8

const (
	Single Linkage = iota
	Complete
	Average
	Ward
)

// AgglomerativeOptions chooses a dendrogram linkage and initial cut.
// Clusters=0 defaults to min(2,N). Ward requires Euclidean distance.
type AgglomerativeOptions struct {
	Clusters int
	Linkage  Linkage
	Metric   neighbors.Metric
}

// Merge joins two existing cluster IDs into N+mergeIndex. Distance is
// the linkage height; Size is the merged observation count.
type Merge struct {
	Left, Right int
	Distance    float64
	Size        int
}
type Agglomerative struct {
	samples, clusters int
	opts              AgglomerativeOptions
	merges            []Merge
}

func (m *Agglomerative) Merges() []Merge {
	if m == nil {
		return nil
	}
	return slices.Clone(m.merges)
}
func (m *Agglomerative) ClusterCount() int {
	if m == nil {
		return 0
	}
	return m.clusters
}
func (m *Agglomerative) Labels() []int {
	if m == nil {
		return nil
	}
	v, _ := m.Cut(m.clusters)
	return v
}
func agglomerativeOptions(o AgglomerativeOptions, n int) (AgglomerativeOptions, error) {
	if o.Clusters == 0 {
		o.Clusters = min(2, n)
	}
	if o.Clusters < 1 || o.Clusters > n || o.Linkage > Ward || o.Metric > neighbors.Manhattan || o.Linkage == Ward && o.Metric != neighbors.Euclidean {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}

type pair struct {
	a, b, left, right int
	d                 float64
}

func linkageDistance(kind Linkage, da, db, dab float64, na, nb, nv int) float64 {
	switch kind {
	case Single:
		return min(da, db)
	case Complete:
		return max(da, db)
	case Average:
		total := float64(na + nb)
		return da*(float64(na)/total) + db*(float64(nb)/total)
	default:
		scale := max(da, db, dab)
		if scale == 0 {
			return 0
		}
		a, b, c := da/scale, db/scale, dab/scale
		total := float64(na + nb + nv)
		v := float64(na+nv)/total*a*a + float64(nb+nv)/total*b*b - float64(nv)/total*c*c
		return scale * math.Sqrt(max(0, v))
	}
}

// FitAgglomerative builds the complete dendrogram with a lazy heap over
// exact pair distances and Lance-Williams updates (O(N² log N) time,
// O(N²) memory, plus initial distance construction).
func FitAgglomerative(ctx context.Context, x dense.Matrix[float64], o AgglomerativeOptions) (*Agglomerative, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	n := x.Rows()
	o, err := agglomerativeOptions(o, n)
	if err != nil {
		return nil, err
	}
	if n > math.MaxInt/2 {
		return nil, learning.ErrDimension
	}
	d, err := dense.Zeros[float64](n, n)
	if err != nil {
		return nil, learning.ErrDimension
	}
	id, size := make([]int, n), make([]int, n)
	for i := range id {
		id[i] = i
		size[i] = 1
	}
	h := heap.New(func(a, b pair) bool {
		if a.d != b.d {
			return a.d < b.d
		}
		if a.left != b.left {
			return a.left < b.left
		}
		return a.right < b.right
	})
	push := func(a, b int, v float64) {
		if id[a] > id[b] {
			a, b = b, a
		}
		h.Insert(pair{a, b, id[a], id[b], v})
	}
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j := i + 1; j < n; j++ {
			v := mathx.Distance(x.Row(i), x.Row(j), o.Metric == neighbors.Manhattan)
			if !check.Finite(v) {
				return nil, learning.ErrNonFinite
			}
			d.Set(i, j, v)
			d.Set(j, i, v)
			push(i, j, v)
		}
	}
	m := &Agglomerative{n, o.Clusters, o, make([]Merge, 0, n-1)}
	for step := 0; step < n-1; step++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var p pair
		for {
			var ok bool
			p, ok = h.Extract()
			if !ok {
				return nil, learning.ErrNonFinite
			}
			if id[p.a] == p.left && id[p.b] == p.right {
				break
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		a, b := p.a, p.b
		na, nb := size[a], size[b]
		m.merges = append(m.merges, Merge{p.left, p.right, p.d, na + nb})
		id[a] = n + step
		size[a] = na + nb
		id[b] = -1
		size[b] = 0
		for v, c := range id {
			if c < 0 || v == a {
				continue
			}
			dist := linkageDistance(o.Linkage, d.At(a, v), d.At(b, v), p.d, na, nb, size[v])
			if !check.Finite(dist) {
				return nil, learning.ErrNonFinite
			}
			dist = max(dist, p.d) // reducible linkages are monotone; remove roundoff inversions.
			d.Set(a, v, dist)
			d.Set(v, a, dist)
			push(a, v, dist)
		}
	}
	return m, nil
}

// Cut returns labels for a specified cluster count. Cluster IDs are assigned
// by first row occurrence, independent of internal dendrogram node IDs.
func (m *Agglomerative) Cut(k int) ([]int, error) {
	if m == nil || m.samples == 0 {
		return nil, learning.ErrNotFitted
	}
	if k < 1 || k > m.samples {
		return nil, learning.ErrInvalidOption
	}
	n := m.samples
	parent := make([]int, 2*n-1)
	for i := range parent {
		parent[i] = i
	}
	for i, v := range m.merges[:n-k] {
		parent[v.Left] = n + i
		parent[v.Right] = n + i
	}
	ids := map[int]int{}
	out := make([]int, n)
	for i := 0; i < n; i++ {
		r := i
		for parent[r] != r {
			r = parent[r]
		}
		for j := i; parent[j] != j; {
			p := parent[j]
			parent[j] = r
			j = p
		}
		v, ok := ids[r]
		if !ok {
			v = len(ids)
			ids[r] = v
		}
		out[i] = v
	}
	return out, nil
}
func (m *Agglomerative) CutDistance(threshold float64) ([]int, error) {
	if m == nil || m.samples == 0 {
		return nil, learning.ErrNotFitted
	}
	if !check.Finite(threshold) || threshold < 0 {
		return nil, learning.ErrInvalidOption
	}
	i := sort.Search(len(m.merges), func(i int) bool { return m.merges[i].Distance > threshold })
	return m.Cut(m.samples - i)
}

type agglomerativeState struct {
	Samples int
	Options AgglomerativeOptions
	Merges  []Merge
}

func (m *Agglomerative) MarshalBinary() ([]byte, error) {
	if m == nil || m.samples == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("clustering.agglomerative", agglomerativeState{m.samples, m.opts, m.merges})
}
func (m *Agglomerative) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s agglomerativeState
	if err := modelio.Decode(b, "clustering.agglomerative", &s); err != nil {
		return err
	}
	n := s.Samples
	if n < 1 || n > math.MaxInt/2 || len(s.Merges) != n-1 {
		return learning.ErrDimension
	}
	o, err := agglomerativeOptions(s.Options, n)
	if err != nil || o != s.Options {
		return learning.ErrInvalidOption
	}
	active := make([]int, 2*n-1)
	for i := 0; i < n; i++ {
		active[i] = 1
	}
	previous := 0.
	for i, v := range s.Merges {
		next := n + i
		if v.Left < 0 || v.Right <= v.Left || v.Right >= next || active[v.Left] == 0 || active[v.Right] == 0 || !check.Finite(v.Distance) || v.Distance < previous || v.Size != active[v.Left]+active[v.Right] {
			return learning.ErrInvalidOption
		}
		active[v.Left], active[v.Right] = 0, 0
		active[next] = v.Size
		previous = v.Distance
	}
	*m = Agglomerative{n, o.Clusters, o, s.Merges}
	return nil
}
