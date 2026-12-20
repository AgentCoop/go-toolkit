// Package clustering contains unsupervised clustering models.
package clustering

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/resident"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/view"
	"go-toolkit/ds/matrix/dense"
)

// KMeansOptions configures Lloyd iterations with seeded k-means++ starts.
// Zero MaxIterations, Tolerance, Restarts and BatchSize select 300, 1e-6,
// 1 and 1024, respectively. Tolerance is the largest absolute centroid
// movement (Euclidean norm). BatchSize bounds the distance scratch matrix;
// this is full-batch K-Means, not mini-batch learning.
type KMeansOptions struct {
	Clusters, MaxIterations, Restarts, BatchSize int
	Tolerance                                    float64
	Seed                                         int64
}
type KMeansStats struct {
	Iterations int
	Inertia    float64 // sum of squared distances to the assigned centroid
	Converged  bool
}
type KMeans struct {
	centers dense.Matrix[float64] // centered coordinates
	offset  []float64
	labels  []int
	stats   KMeansStats
}

func (m *KMeans) Labels() []int {
	if m == nil {
		return nil
	}
	return slices.Clone(m.labels)
}
func (m *KMeans) Stats() KMeansStats {
	if m == nil {
		return KMeansStats{}
	}
	return m.stats
}

// Centers returns detached centroid rows in the original coordinates.
func (m *KMeans) Centers() dense.Matrix[float64] {
	if m == nil {
		return dense.Matrix[float64]{}
	}
	out := m.centers.Clone()
	for i := 0; i < out.Rows(); i++ {
		for j, v := range out.Row(i) {
			out.Set(i, j, v+m.offset[j])
		}
	}
	return out
}

// Predict assigns nearest centroids; exact ties select the lowest cluster ID.
func (m *KMeans) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil || !m.centers.Valid() {
		return nil, learning.ErrNotFitted
	}
	x, err := check.Center(x, m.offset)
	if err != nil {
		return nil, err
	}
	out := make([]int, x.Rows())
	for i := range out {
		best := math.Inf(1)
		for j := 0; j < m.centers.Rows(); j++ {
			d, err := distance(x.Row(i), m.centers.Row(j))
			if err != nil {
				return nil, err
			}
			if d < best {
				best = d
				out[i] = j
			}
		}
	}
	return out, nil
}

// FitKMeans performs seeded k-means++ initialization and Lloyd iterations.
// Matrix products for pairwise squared distances execute on the selected
// backend in row batches. Dataset storage is uploaded once; assignment,
// centroid updates and initialization are host-side. No backend fallback
// occurs. Empty clusters are reseeded at the farthest current observations.
// A finite best model and ErrNoConvergence are returned on iteration limit.
func FitKMeans(ctx context.Context, e *compute.Execution, x dense.Matrix[float64], o KMeansOptions) (model *KMeans, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	if err = check.Matrix(x); err != nil {
		return nil, err
	}
	n, p := x.Rows(), x.Cols()
	if o.MaxIterations == 0 {
		o.MaxIterations = 300
	}
	if o.Tolerance == 0 {
		o.Tolerance = 1e-6
	}
	if o.Restarts == 0 {
		o.Restarts = 1
	}
	if o.BatchSize == 0 {
		o.BatchSize = 1024
	}
	if o.Clusters < 1 || o.Clusters > n || o.MaxIterations < 1 || o.Restarts < 1 || o.BatchSize < 1 || !check.Finite(o.Tolerance) || o.Tolerance <= 0 {
		return nil, learning.ErrInvalidOption
	}
	k := o.Clusters
	block := min(o.BatchSize, n)
	offset, err := check.ColumnMeans(x)
	if err != nil {
		return nil, err
	}
	centered, err := check.Center(x, offset)
	if err != nil {
		return nil, err
	}
	norms, err := rowNorms(centered)
	if err != nil {
		return nil, err
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, w.Close()) }()
	points, err := resident.UploadMatrix(ctx, w, n, p, centered.Data())
	if err != nil {
		return nil, err
	}
	cdev, cflat, err := resident.AllocMatrix[float64](ctx, w, k, p)
	if err != nil {
		return nil, err
	}
	ddev, dflat, err := resident.AllocMatrix[float64](ctx, w, block, k)
	if err != nil {
		return nil, err
	}
	work := assigner{ctx: ctx, w: w, points: points, cdev: cdev, cflat: cflat, ddev: ddev, dflat: dflat, x: centered, norms: norms, host: make([]float64, block*k)}
	rng := rand.New(rand.NewSource(o.Seed))
	for restart := 0; restart < o.Restarts; restart++ {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		centers, err := initialize(ctx, centered, k, rng)
		if err != nil {
			return nil, err
		}
		labels := make([]int, n)
		distances := make([]float64, n)
		var stats KMeansStats
		for stats.Iterations < o.MaxIterations {
			if err = work.assign(centers, labels, distances); err != nil {
				return nil, err
			}
			next, err := update(ctx, centered, labels, distances, k)
			if err != nil {
				return nil, err
			}
			var shift float64
			for i := 0; i < k; i++ {
				d, err := distance(centers.Row(i), next.Row(i))
				if err != nil {
					return nil, err
				}
				shift = max(shift, math.Sqrt(d))
			}
			centers = next
			stats.Iterations++
			if shift <= o.Tolerance {
				stats.Converged = true
				break
			}
		}
		// Publish labels/inertia consistent with the final centroids, not the
		// assignments from before the last centroid update.
		if err = work.assign(centers, labels, distances); err != nil {
			return nil, err
		}
		for _, d := range distances {
			stats.Inertia += d
		}
		if !check.Finite(stats.Inertia) {
			return nil, learning.ErrNonFinite
		}
		// Favor a converged restart; compare inertia within the same status.
		if model == nil || (stats.Converged && !model.stats.Converged) || (stats.Converged == model.stats.Converged && stats.Inertia < model.stats.Inertia) {
			model = &KMeans{centers, offset, labels, stats}
		}
	}
	if err = check.Values(model.Centers().Data()); err != nil {
		return nil, err
	}
	if !model.stats.Converged {
		return model, learning.ErrNoConvergence
	}
	return model, nil
}

// distance works in centered coordinates, avoiding subtraction of nearly
// equal large squared norms. Nonrepresentable squared distances are errors.
func distance(a, b []float64) (float64, error) {
	var total float64
	for j, v := range a {
		d := v - b[j]
		total += d * d
	}
	if !check.Finite(total) {
		return 0, learning.ErrNonFinite
	}
	return total, nil
}
func rowNorms(x dense.Matrix[float64]) ([]float64, error) {
	out := make([]float64, x.Rows())
	for i := range out {
		for _, v := range x.Row(i) {
			out[i] += v * v
		}
		if !check.Finite(out[i]) {
			return nil, learning.ErrNonFinite
		}
	}
	return out, nil
}
func initialize(ctx context.Context, x dense.Matrix[float64], k int, rng *rand.Rand) (dense.Matrix[float64], error) {
	centers, err := dense.Zeros[float64](k, x.Cols())
	if err != nil {
		return centers, err
	}
	n := x.Rows()
	used := make([]bool, n)
	best := make([]float64, n)
	for i := range best {
		best[i] = math.Inf(1)
	}
	idx := rng.Intn(n)
	for c := 0; c < k; c++ {
		if err = ctx.Err(); err != nil {
			return centers, err
		}
		used[idx] = true
		copy(centers.Row(c), x.Row(idx))
		if c == k-1 {
			break
		}
		var top float64
		for i := 0; i < n; i++ {
			if i%256 == 0 {
				if err = ctx.Err(); err != nil {
					return centers, err
				}
			}
			d, err := distance(x.Row(i), centers.Row(c))
			if err != nil {
				return centers, err
			}
			best[i] = min(best[i], d)
			if !used[i] {
				top = max(top, best[i])
			}
		}
		idx = -1
		if top > 0 {
			var total float64
			for i, d := range best {
				if !used[i] {
					total += d / top
				}
			}
			r := rng.Float64() * total
			for i, d := range best {
				if used[i] || d == 0 {
					continue
				}
				idx = i
				r -= d / top
				if r < 0 {
					break
				}
			}
		}
		// All remaining points can be duplicates; choose a fresh row.
		if idx < 0 {
			for i, u := range used {
				if !u {
					idx = i
					break
				}
			}
		}
	}
	return centers, nil
}

type assigner struct {
	ctx                context.Context
	w                  *resident.Workspace
	points, cdev, ddev view.Matrix[float64]
	cflat, dflat       view.Vector[float64]
	x                  dense.Matrix[float64]
	norms, host        []float64
}

func (a *assigner) assign(centers dense.Matrix[float64], labels []int, distances []float64) error {
	if err := resident.Write(a.ctx, a.w, a.cflat, centers.Data()); err != nil {
		return err
	}
	cnorm, err := rowNorms(centers)
	if err != nil {
		return err
	}
	k := centers.Rows()
	block := a.ddev.Rows()
	ops := linalg.Float64()
	for start := 0; start < a.x.Rows(); {
		if err := a.ctx.Err(); err != nil {
			return err
		}
		count := min(block, a.x.Rows()-start)
		end := start + count
		xv, err := a.points.Submatrix(start, end, 0, a.points.Cols())
		if err != nil {
			return err
		}
		out, err := a.ddev.Submatrix(0, count, 0, k)
		if err != nil {
			return err
		}
		if err = ops.GEMM(a.ctx, a.w.Exec, out, xv, a.cdev.Transpose(), -2, 0); err != nil {
			return err
		}
		flat, err := a.dflat.Slice(0, count*k)
		if err != nil {
			return err
		}
		host := a.host[:count*k]
		if err = resident.Read(a.ctx, a.w, flat, host); err != nil {
			return err
		}
		for i := 0; i < count; i++ {
			row := start + i
			best := math.Inf(1)
			idx := 0
			for j := 0; j < k; j++ {
				// ||x-c||² = ||x||² + ||c||² - 2*x*cᵀ. Recompute
				// cancellation-sensitive distances directly. The margin
				// scales with the contraction length.
				scale := a.norms[row] + cnorm[j]
				d := scale + host[i*k+j]
				bound := math.Ldexp(1, -48) * float64(a.x.Cols()) * scale
				if !check.Finite(d) || d <= bound {
					d, err = distance(a.x.Row(row), centers.Row(j))
					if err != nil {
						return err
					}
				}
				// When two computed distances are too close to order
				// reliably, compare them directly as well.
				if j > 0 && math.Abs(d-best) <= bound+math.Ldexp(1, -48)*float64(a.x.Cols())*(a.norms[row]+cnorm[idx]) {
					d, err = distance(a.x.Row(row), centers.Row(j))
					if err != nil {
						return err
					}
					best, err = distance(a.x.Row(row), centers.Row(idx))
					if err != nil {
						return err
					}
				}
				if d < best {
					best = d
					idx = j
				}
			}
			// Compute the winning distance directly for the inertia and
			// empty-cluster reseeding, rather than from rounded GEMM output.
			best, err = distance(a.x.Row(row), centers.Row(idx))
			if err != nil {
				return err
			}
			labels[row] = idx
			distances[row] = best
		}
		start = end
	}
	return nil
}
func update(ctx context.Context, x dense.Matrix[float64], labels []int, distances []float64, k int) (dense.Matrix[float64], error) {
	out, err := dense.Zeros[float64](k, x.Cols())
	if err != nil {
		return out, err
	}
	counts := make([]int, k)
	for _, c := range labels {
		counts[c]++
	}
	for i, c := range labels {
		if i%256 == 0 {
			if err = ctx.Err(); err != nil {
				return out, err
			}
		}
		row := out.Row(c)
		for j, v := range x.Row(i) {
			row[j] += v / float64(counts[c])
		}
	}
	used := make([]bool, len(labels))
	for c, n := range counts {
		if n > 0 {
			continue
		}
		idx := -1
		for i, d := range distances {
			if !used[i] && (idx < 0 || d > distances[idx]) {
				idx = i
			}
		}
		used[idx] = true
		copy(out.Row(c), x.Row(idx))
	}
	if err = check.Values(out.Data()); err != nil {
		return out, err
	}
	return out, nil
}
