package clustering

import (
	"context"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

// MiniBatchOptions selects K-Means++ seeding and fixed-epoch fitting.
// Clusters=0 defaults to 2, BatchSize=0 to max(256,K), Epochs=0 to 10.
// PartialFit uses the supplied batch size; the first batch needs K rows.
type MiniBatchOptions struct {
	Clusters, BatchSize, Epochs int
	Seed                        int64
}
type MiniBatchKMeans struct {
	features      int
	opts          MiniBatchOptions
	centers       dense.Matrix[float64]
	counts        []uint64
	seen, batches uint64
}

func miniOptions(o MiniBatchOptions) (MiniBatchOptions, error) {
	if o.Clusters == 0 {
		o.Clusters = 2
	}
	if o.BatchSize == 0 {
		o.BatchSize = max(256, o.Clusters)
	}
	if o.Epochs == 0 {
		o.Epochs = 10
	}
	if o.Clusters < 1 || o.BatchSize < o.Clusters || o.Epochs < 1 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func NewMiniBatchKMeans(features int, o MiniBatchOptions) (*MiniBatchKMeans, error) {
	o, err := miniOptions(o)
	if err != nil {
		return nil, err
	}
	if features < 1 || features > math.MaxInt/o.Clusters {
		return nil, learning.ErrDimension
	}
	return &MiniBatchKMeans{features: features, opts: o, counts: make([]uint64, o.Clusters)}, nil
}
func (m *MiniBatchKMeans) Centers() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	return m.centers.Clone()
}
func (m *MiniBatchKMeans) Counts() []uint64 {
	if m == nil {
		return nil
	}
	return slices.Clone(m.counts)
}
func (m *MiniBatchKMeans) SamplesSeen() uint64 {
	if m == nil {
		return 0
	}
	return m.seen
}
func (m *MiniBatchKMeans) BatchesSeen() uint64 {
	if m == nil {
		return 0
	}
	return m.batches
}
func miniAssign(row []float64, centers dense.Matrix[float64]) (int, float64, error) {
	best, id := math.Inf(1), 0
	for j := 0; j < centers.Rows(); j++ {
		d, err := distance(row, centers.Row(j))
		if err != nil {
			return 0, 0, err
		}
		if d < best {
			best, id = d, j
		}
	}
	return id, best, nil
}

// PartialFit assigns against frozen pre-batch centers, then merges each
// assigned observation into its centroid using cumulative counts. Empty
// clusters retain their seeded or previous location. The update is atomic.
func (m *MiniBatchKMeans) PartialFit(ctx context.Context, x dense.Matrix[float64]) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if m == nil || m.features == 0 {
		return learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return err
	}
	if uint64(x.Rows()) > math.MaxUint64-m.seen || m.batches == math.MaxUint64 {
		return learning.ErrInvalidOption
	}
	prior := m.centers
	if !prior.Valid() {
		if x.Rows() < m.opts.Clusters {
			return learning.ErrDimension
		}
		var err error
		prior, err = initialize(ctx, x, m.opts.Clusters, rand.New(rand.NewSource(m.opts.Seed)))
		if err != nil {
			return err
		}
	}
	next := prior.Clone()
	counts := slices.Clone(m.counts)
	for i := 0; i < x.Rows(); i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		c, _, err := miniAssign(x.Row(i), prior)
		if err != nil {
			return err
		}
		counts[c]++
		n := float64(counts[c])
		row := next.Row(c)
		for j, v := range x.Row(i) {
			if counts[c] == 1 {
				row[j] = v
			} else {
				row[j] += (v - row[j]) / n
			}
			if !check.Finite(row[j]) {
				return learning.ErrNonFinite
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	m.centers, m.counts = next, counts
	m.seen += uint64(x.Rows())
	m.batches++
	return nil
}
func (m *MiniBatchKMeans) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil || !m.centers.Valid() {
		return nil, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return nil, err
	}
	y := make([]int, x.Rows())
	for i := range y {
		c, _, err := miniAssign(x.Row(i), m.centers)
		if err != nil {
			return nil, err
		}
		y[i] = c
	}
	return y, nil
}
func (m *MiniBatchKMeans) Inertia(x dense.Matrix[float64]) (float64, error) {
	if m == nil || !m.centers.Valid() {
		return 0, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return 0, err
	}
	total := 0.
	for i := 0; i < x.Rows(); i++ {
		_, d, err := miniAssign(x.Row(i), m.centers)
		if err != nil {
			return 0, err
		}
		total += d
	}
	if !check.Finite(total) {
		return 0, learning.ErrNonFinite
	}
	return total, nil
}

// FitMiniBatchKMeans runs seeded shuffled passes through the supplied data.
// It deliberately uses a fixed epoch budget rather than a convergence claim.
func FitMiniBatchKMeans(ctx context.Context, x dense.Matrix[float64], o MiniBatchOptions) (*MiniBatchKMeans, error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	m, err := NewMiniBatchKMeans(x.Cols(), o)
	if err != nil {
		return nil, err
	}
	if x.Rows() < m.opts.Clusters {
		return nil, learning.ErrDimension
	}
	rng := rand.New(rand.NewSource(m.opts.Seed))
	n := x.Rows()
	size := min(n, m.opts.BatchSize)
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	for ep := 0; ep < m.opts.Epochs; ep++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rng.Shuffle(n, func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		for begin := 0; begin < n; {
			end := begin + min(size, n-begin)
			batch, err := dense.Zeros[float64](end-begin, x.Cols())
			if err != nil {
				return nil, learning.ErrDimension
			}
			for i, j := range idx[begin:end] {
				copy(batch.Row(i), x.Row(j))
			}
			if err := m.PartialFit(ctx, batch); err != nil {
				return nil, err
			}
			begin = end
		}
	}
	return m, nil
}

type miniState struct {
	Features      int
	Options       MiniBatchOptions
	Centers       modelio.Matrix
	Counts        []uint64
	Seen, Batches uint64
}

func (m *MiniBatchKMeans) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("clustering.minibatch-kmeans", miniState{m.features, m.opts, modelio.Pack(m.centers), m.counts, m.seen, m.batches})
}
func (m *MiniBatchKMeans) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s miniState
	if err := modelio.Decode(b, "clustering.minibatch-kmeans", &s); err != nil {
		return err
	}
	o, err := miniOptions(s.Options)
	if err != nil || o != s.Options || s.Features < 1 || len(s.Counts) != o.Clusters || s.Batches > s.Seen {
		return learning.ErrInvalidOption
	}
	total := uint64(0)
	for _, v := range s.Counts {
		if math.MaxUint64-total < v {
			return learning.ErrInvalidOption
		}
		total += v
	}
	if total != s.Seen {
		return learning.ErrInvalidOption
	}
	var centers dense.Matrix[float64]
	if s.Seen == 0 {
		if s.Batches != 0 || s.Centers.Rows != 0 || s.Centers.Cols != 0 || len(s.Centers.Values) != 0 {
			return learning.ErrInvalidOption
		}
	} else {
		if s.Batches == 0 || s.Seen < uint64(o.Clusters) {
			return learning.ErrInvalidOption
		}
		centers, err = s.Centers.Unpack()
		if err != nil {
			return err
		}
		if centers.Rows() != o.Clusters || centers.Cols() != s.Features {
			return learning.ErrDimension
		}
	}
	*m = MiniBatchKMeans{s.Features, o, centers, s.Counts, s.Seen, s.Batches}
	return nil
}
