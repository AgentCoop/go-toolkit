// Package csc provides compressed sparse column structural storage.
package csc

import (
	"fmt"
	"math"
	"slices"
	"sort"
)

// Coordinate identifies a zero-based structural matrix entry.
type Coordinate struct{ Row, Col int }

// Pattern is an immutable canonical CSC sparsity structure. Column offsets
// have length Cols()+1; row indices are strictly increasing in each column.
// It owns no numerical values, so many systems can share the same structure.
type Pattern struct {
	rows, cols       int
	offsets, indices []int
}

// NewPattern validates dimensions/coordinates, deduplicates entries and
// canonicalizes their order by column, then row. Empty dimensions are valid.
func NewPattern(rows, cols int, entries []Coordinate) (*Pattern, error) {
	if rows < 0 || cols < 0 || cols == math.MaxInt {
		return nil, fmt.Errorf("csc: invalid shape %dx%d", rows, cols)
	}
	xs := slices.Clone(entries)
	for _, x := range xs {
		if x.Row < 0 || x.Row >= rows || x.Col < 0 || x.Col >= cols {
			return nil, fmt.Errorf("csc: entry (%d,%d) outside %dx%d", x.Row, x.Col, rows, cols)
		}
	}
	sort.Slice(xs, func(i, j int) bool {
		if xs[i].Col != xs[j].Col {
			return xs[i].Col < xs[j].Col
		}
		return xs[i].Row < xs[j].Row
	})
	offsets := make([]int, cols+1)
	indices := make([]int, 0, len(xs))
	var prev Coordinate
	for i, x := range xs {
		if i > 0 && x == prev {
			continue
		}
		prev = x
		offsets[x.Col+1]++
		indices = append(indices, x.Row)
	}
	for i := 1; i < len(offsets); i++ {
		offsets[i] += offsets[i-1]
	}
	return &Pattern{rows: rows, cols: cols, offsets: offsets, indices: indices}, nil
}

func (p *Pattern) Rows() int             { return p.rows }
func (p *Pattern) Cols() int             { return p.cols }
func (p *Pattern) NNZ() int              { return len(p.indices) }
func (p *Pattern) ColumnPointers() []int { return slices.Clone(p.offsets) }
func (p *Pattern) RowIndices() []int     { return slices.Clone(p.indices) }

// Slot returns the zero-based offset into a numerical CSC values array.
func (p *Pattern) Slot(row, col int) (int, bool) {
	if p == nil || row < 0 || row >= p.rows || col < 0 || col >= p.cols {
		return -1, false
	}
	begin, end := p.offsets[col], p.offsets[col+1]
	pos, ok := slices.BinarySearch(p.indices[begin:end], row)
	if !ok {
		return -1, false
	}
	return begin + pos, true
}
