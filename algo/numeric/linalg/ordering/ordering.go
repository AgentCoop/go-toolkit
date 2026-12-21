// Package ordering analyzes structural CSC patterns independently of values.
package ordering

import (
	"context"
	"errors"
	"maps"
	"math"
	"slices"
	"sort"

	"go-toolkit/ds/heap"
	"go-toolkit/ds/matrix/permutation"
	"go-toolkit/ds/matrix/sparse/csc"
)

var (
	ErrDimension = errors.New("ordering: invalid pattern or options")
	ErrFillLimit = errors.New("ordering: structural graph edge limit exceeded")
)

type Method uint8

const (
	// Natural preserves the original rows and columns.
	Natural Method = iota
	// RCM uses reverse Cuthill-McKee on the undirected A+A^T structure.
	RCM
	// MinimumDegree uses exact minimum-degree elimination on A+A^T.
	MinimumDegree
	// ColumnMinimumDegree uses exact minimum degree on the column intersection
	// graph (A^T*A structure); only columns are permuted. It is not COLAMD.
	ColumnMinimumDegree
	// BlockTriangular finds a matched diagonal and upper block triangular form.
	BlockTriangular
)

func (m Method) String() string {
	switch m {
	case Natural:
		return "natural"
	case RCM:
		return "rcm"
	case MinimumDegree:
		return "minimum_degree"
	case ColumnMinimumDegree:
		return "column_minimum_degree"
	case BlockTriangular:
		return "block_triangular"
	default:
		return "unknown"
	}
}

type Options struct {
	Method Method
	// MaxEdges bounds the number of simultaneously stored undirected graph
	// edges and total off-diagonal symbolic factor entries (or BTF structural
	// entries). Zero selects ten million.
	MaxEdges int
}

// Stats describes symbolic elimination on the selected undirected graph,
// not the size of pivoted numerical LU for a general unsymmetric matrix.
type Stats struct {
	StructuralNNZ int
	GraphEdges    int
	FillEdges     int
	// FactorNNZ estimates one triangular factor, including the diagonal.
	// It is zero when no elimination graph is computed (BTF/custom permutation).
	FactorNNZ int
}

// Plan owns the reordered pattern, slot map and symbolic elimination tree.
// The numerical values and row pivots are not part of this immutable object.
type Plan struct {
	blocks          []int
	source, pattern *csc.Pattern
	rows, cols      permutation.Permutation
	slots, parent   []int
	stats           Stats
}

// BlockOffsets returns the boundaries of matched diagonal blocks for BTF.
// Other ordering methods return nil.
func (p *Plan) BlockOffsets() []int { return slices.Clone(p.blocks) }

func (p *Plan) Source() *csc.Pattern          { return p.source }
func (p *Plan) Pattern() *csc.Pattern         { return p.pattern }
func (p *Plan) Rows() permutation.Permutation { return p.rows }
func (p *Plan) Cols() permutation.Permutation { return p.cols }
func (p *Plan) Stats() Stats                  { return p.stats }

// EliminationTree returns parents in reordered graph coordinates (-1 roots).
func (p *Plan) EliminationTree() []int { return slices.Clone(p.parent) }

// PermuteValues remaps CSC values without rebuilding structural metadata.
func PermuteValues[T any](p *Plan, values []T) ([]T, error) {
	if p == nil || p.source == nil || len(values) != p.source.NNZ() {
		return nil, ErrDimension
	}
	v := make([]T, len(values))
	for old, newIndex := range p.slots {
		v[newIndex] = values[old]
	}
	return v, nil
}

type graph struct {
	adj          []map[int]struct{}
	edges, limit int
}

func (g *graph) link(a, b int) (bool, error) {
	if a == b {
		return false, nil
	}
	if _, exists := g.adj[a][b]; exists {
		return false, nil
	}
	if g.edges >= g.limit {
		return false, ErrFillLimit
	}
	if g.adj[a] == nil {
		g.adj[a] = make(map[int]struct{})
	}
	if g.adj[b] == nil {
		g.adj[b] = make(map[int]struct{})
	}
	g.adj[a][b] = struct{}{}
	g.adj[b][a] = struct{}{}
	g.edges++
	return true, nil
}
func build(ctx context.Context, p *csc.Pattern, o Options) (*graph, error) {
	n := p.Rows()
	g := &graph{adj: make([]map[int]struct{}, n), limit: o.MaxEdges}
	cp, ri := p.ColumnPointers(), p.RowIndices()
	if o.Method == ColumnMinimumDegree {
		rows := make([][]int, n)
		for j := 0; j < n; j++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for k := cp[j]; k < cp[j+1]; k++ {
				i := ri[k]
				rows[i] = append(rows[i], j)
			}
		}
		for _, row := range rows {
			for i, a := range row {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				for _, b := range row[i+1:] {
					if _, err := g.link(a, b); err != nil {
						return nil, err
					}
				}
			}
		}
	} else {
		for j := 0; j < n; j++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for k := cp[j]; k < cp[j+1]; k++ {
				if _, err := g.link(ri[k], j); err != nil {
					return nil, err
				}
			}
		}
	}
	return g, nil
}

type vertex struct{ id, degree int }

func before(a, b vertex) bool { return a.degree < b.degree || a.degree == b.degree && a.id < b.id }

func rcm(ctx context.Context, g *graph) ([]int, error) {
	n := len(g.adj)
	seeds := make([]vertex, n)
	for i := range seeds {
		seeds[i] = vertex{i, len(g.adj[i])}
	}
	sort.Slice(seeds, func(i, j int) bool { return before(seeds[i], seeds[j]) })
	seen := make([]bool, n)
	order := make([]int, 0, n)
	for _, seed := range seeds {
		if seen[seed.id] {
			continue
		}
		start := len(order)
		order = append(order, seed.id)
		seen[seed.id] = true
		for k := start; k < len(order); k++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			next := make([]vertex, 0, len(g.adj[order[k]]))
			for j := range g.adj[order[k]] {
				if !seen[j] {
					next = append(next, vertex{j, len(g.adj[j])})
				}
			}
			sort.Slice(next, func(i, j int) bool { return before(next[i], next[j]) })
			for _, v := range next {
				seen[v.id] = true
				order = append(order, v.id)
			}
		}
		slices.Reverse(order[start:])
	}
	return order, nil
}

// eliminate eliminates vertices and records symbolic parent/fill. Exact
// minimum degree uses indexed heap updates (no unbounded stale heap entries).
func eliminate(ctx context.Context, g *graph, order []int, minDegree bool, stats *Stats) ([]int, []int, error) {
	n := len(g.adj)
	neighbors := make([][]int, n)
	parent := make([]int, n)
	var h *heap.Heap[vertex]
	var handles []*heap.Handle[vertex]
	if minDegree {
		h = heap.New(before)
		handles = make([]*heap.Handle[vertex], n)
		order = make([]int, n)
		for i := range handles {
			handles[i] = h.Push(vertex{i, len(g.adj[i])})
		}
	}
	stats.FactorNNZ = n
	for k := 0; k < n; k++ {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if minDegree {
			v, _ := h.Extract()
			order[k] = v.id
		}
		v := order[k]
		adj := slices.Sorted(maps.Keys(g.adj[v]))
		neighbors[k] = adj
		if len(adj) > math.MaxInt-stats.FactorNNZ {
			return nil, nil, ErrFillLimit
		}
		stats.FactorNNZ += len(adj)
		if stats.FactorNNZ-n > g.limit {
			return nil, nil, ErrFillLimit
		}
		for _, a := range adj {
			delete(g.adj[a], v)
			g.edges--
		}
		g.adj[v] = nil
		for i, a := range adj {
			if err := ctx.Err(); err != nil {
				return nil, nil, err
			}
			for _, b := range adj[i+1:] {
				added, err := g.link(a, b)
				if err != nil {
					return nil, nil, err
				}
				if added {
					if stats.FillEdges == math.MaxInt {
						return nil, nil, ErrFillLimit
					}
					stats.FillEdges++
				}
			}
		}
		if minDegree {
			for _, a := range adj {
				h.Update(handles[a], vertex{a, len(g.adj[a])})
			}
		}
	}
	inv := make([]int, n)
	for k, v := range order {
		inv[v] = k
	}
	for k, adj := range neighbors {
		parent[k] = -1
		for _, v := range adj {
			j := inv[v]
			if parent[k] < 0 || j < parent[k] {
				parent[k] = j
			}
		}
	}
	return order, parent, nil
}

// Analyze creates a plan for a square CSC structure. Its permutation obeys
// A'[i,j]=A[Rows().At(i),Cols().At(j)]. It can be reused for new values.
func Analyze(ctx context.Context, p *csc.Pattern, o Options) (*Plan, error) {
	if ctx == nil || p == nil || p.Rows() != p.Cols() || o.Method > BlockTriangular || o.MaxEdges < 0 {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if o.MaxEdges == 0 {
		o.MaxEdges = 10_000_000
	}
	if o.Method == BlockTriangular {
		return analyzeBlocks(ctx, p, o)
	}
	g, err := build(ctx, p, o)
	if err != nil {
		return nil, err
	}
	stats := Stats{StructuralNNZ: p.NNZ(), GraphEdges: g.edges}
	order := permutation.Identity(p.Rows()).Indices()
	if o.Method == RCM {
		order, err = rcm(ctx, g)
		if err != nil {
			return nil, err
		}
	}
	order, parent, err := eliminate(ctx, g, order, o.Method == MinimumDegree || o.Method == ColumnMinimumDegree, &stats)
	if err != nil {
		return nil, err
	}
	cols, err := permutation.New(order)
	if err != nil {
		return nil, err
	}
	rows := cols
	if o.Method == ColumnMinimumDegree {
		rows = permutation.Identity(p.Rows())
	}
	return newPlan(ctx, p, rows, cols, parent, stats)
}
func newPlan(ctx context.Context, p *csc.Pattern, rows, cols permutation.Permutation, parent []int, stats Stats) (*Plan, error) {
	ir, ic := rows.Inverse(), cols.Inverse()
	cp, ri := p.ColumnPointers(), p.RowIndices()
	coords := make([]csc.Coordinate, p.NNZ())
	for j := 0; j < p.Cols(); j++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for k := cp[j]; k < cp[j+1]; k++ {
			coords[k] = csc.Coordinate{Row: ir.At(ri[k]), Col: ic.At(j)}
		}
	}
	reordered, err := csc.NewPattern(p.Rows(), p.Cols(), coords)
	if err != nil {
		return nil, err
	}
	slots := make([]int, len(coords))
	for k, c := range coords {
		slots[k], _ = reordered.Slot(c.Row, c.Col)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &Plan{source: p, pattern: reordered, rows: rows, cols: cols, slots: slots, parent: parent, stats: stats}, nil
}

// WithPermutation constructs a reusable plan using caller-defined row and
// column permutations. It does not construct an elimination graph/tree.
func WithPermutation(ctx context.Context, p *csc.Pattern, rows, cols permutation.Permutation) (*Plan, error) {
	if ctx == nil || p == nil || p.Rows() != p.Cols() || rows.Len() != p.Rows() || cols.Len() != p.Cols() {
		return nil, ErrDimension
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return newPlan(ctx, p, rows, cols, nil, Stats{StructuralNNZ: p.NNZ()})
}
