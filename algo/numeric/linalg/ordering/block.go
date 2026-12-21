package ordering

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/algo/graphs/connectivity"
	"go-toolkit/ds/matrix/permutation"
	"go-toolkit/ds/matrix/sparse/csc"
)

var ErrStructurallySingular = errors.New("ordering: structurally singular matrix")

// StructuralRank computes the maximum number of entries on a permuted
// diagonal using maximum bipartite matching. Supports rectangular patterns.
// A full structural rank does not guarantee numerical nonsingularity.
func StructuralRank(ctx context.Context, p *csc.Pattern) (int, error) {
	if ctx == nil || p == nil {
		return 0, ErrDimension
	}
	_, _, rank, err := matching(ctx, p)
	return rank, err
}

// matching returns column->row and row->column maximum matching. Each
// augmenting path is found by BFS; visitation stamps avoid clearing work
// arrays for each column. No recursion or dense workspace is required.
func matching(ctx context.Context, p *csc.Pattern) ([]int, []int, int, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, 0, err
	}
	n, m := p.Cols(), p.Rows()
	cp, ri := p.ColumnPointers(), p.RowIndices()
	matchedRow, matchedCol := make([]int, n), make([]int, m)
	for i := range matchedRow {
		matchedRow[i] = -1
	}
	for i := range matchedCol {
		matchedCol[i] = -1
	}
	seenCol, seenRow := make([]int, n), make([]int, m)
	parent := make([]int, m)
	queue := make([]int, 0)
	rank := 0
	for start := 0; start < n; start++ {
		if err := ctx.Err(); err != nil {
			return nil, nil, 0, err
		}
		stamp := start + 1
		queue = append(queue[:0], start)
		seenCol[start] = stamp
		end := -1
		for k := 0; k < len(queue) && end < 0; k++ {
			if err := ctx.Err(); err != nil {
				return nil, nil, 0, err
			}
			j := queue[k]
			for s := cp[j]; s < cp[j+1]; s++ {
				if s%1024 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, nil, 0, err
					}
				}
				i := ri[s]
				if seenRow[i] == stamp {
					continue
				}
				seenRow[i] = stamp
				parent[i] = j
				if matchedCol[i] < 0 {
					end = i
					break
				}
				next := matchedCol[i]
				if seenCol[next] != stamp {
					seenCol[next] = stamp
					queue = append(queue, next)
				}
			}
		}
		if end < 0 {
			continue
		}
		rank++
		for end >= 0 {
			j := parent[end]
			old := matchedRow[j]
			matchedRow[j] = end
			matchedCol[end] = j
			end = old
		}
	}
	return matchedRow, matchedCol, rank, nil
}

type directedPattern struct {
	nodes []int
	adj   [][]int
}

func (g directedPattern) Nodes() []int           { return g.nodes }
func (g directedPattern) Successors(i int) []int { return g.adj[i] }

func analyzeBlocks(ctx context.Context, p *csc.Pattern, o Options) (*Plan, error) {
	if p.NNZ() > o.MaxEdges {
		return nil, ErrFillLimit
	}
	row, col, rank, err := matching(ctx, p)
	if err != nil {
		return nil, err
	}
	n := p.Rows()
	if rank != n {
		return nil, fmt.Errorf("%w: structural rank %d of %d", ErrStructurallySingular, rank, n)
	}
	// Match a structural diagonal first. Each row is identified by its
	// matched column, so an entry at (row, col) creates row->col.
	g := directedPattern{nodes: permutation.Identity(n).Indices(), adj: make([][]int, n)}
	cp, ri := p.ColumnPointers(), p.RowIndices()
	for j := 0; j < n; j++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for k := cp[j]; k < cp[j+1]; k++ {
			i := col[ri[k]]
			if i != j {
				g.adj[i] = append(g.adj[i], j)
			}
		}
	}
	components, err := connectivity.StrongComponents(ctx, g)
	if err != nil {
		return nil, err
	}
	rows, cols := make([]int, 0, n), make([]int, 0, n)
	blocks := []int{0}
	for _, component := range components {
		for _, j := range component {
			rows = append(rows, row[j])
			cols = append(cols, j)
		}
		blocks = append(blocks, len(rows))
	}
	r, err := permutation.New(rows)
	if err != nil {
		return nil, err
	}
	c, err := permutation.New(cols)
	if err != nil {
		return nil, err
	}
	plan, err := newPlan(ctx, p, r, c, nil, Stats{StructuralNNZ: p.NNZ()})
	if err != nil {
		return nil, err
	}
	plan.blocks = blocks
	return plan, nil
}
