// Package training provides mini-batch learning and evaluation for resident
// sequential models. Dataset, model and trainer own separate resources.
package training

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"go-toolkit/ds/matrix/dense"
)

// Dataset owns validated row-major features and targets on one execution.
// It is immutable until Close; do not close while training uses it.
type Dataset struct {
	w                     *resident.Workspace
	x, y                  view.Vector[float64]
	rows, inputs, outputs int
	objective             loss.Kind
	closed                bool
	closeErr              error
}

func NewDataset(ctx context.Context, e *compute.Execution, x, y dense.Matrix[float64], objective loss.Kind) (result *Dataset, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	if err = check.Matrix(x); err != nil {
		return nil, err
	}
	if err = objective.ValidateTargets(y); err != nil {
		return nil, err
	}
	if x.Rows() != y.Rows() {
		return nil, learning.ErrDimension
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	d := &Dataset{w: w, rows: x.Rows(), inputs: x.Cols(), outputs: y.Cols(), objective: objective}
	defer func() {
		if err != nil {
			err = errors.Join(err, d.Close())
		}
	}()
	d.x, err = resident.Upload(ctx, w, x.Data())
	if err != nil {
		return nil, err
	}
	d.y, err = resident.Upload(ctx, w, y.Data())
	if err != nil {
		return nil, err
	}
	return d, nil
}

func (d *Dataset) Len() int {
	if d == nil || d.closed {
		return 0
	}
	return d.rows
}
func (d *Dataset) InputSize() int {
	if d == nil {
		return 0
	}
	return d.inputs
}
func (d *Dataset) OutputSize() int {
	if d == nil {
		return 0
	}
	return d.outputs
}
func (d *Dataset) Close() error {
	if d == nil {
		return nil
	}
	if d.closed {
		return d.closeErr
	}
	d.closed = true
	if d.w != nil {
		d.closeErr = d.w.Close()
	}
	d.x = view.Vector[float64]{}
	d.y = view.Vector[float64]{}
	return d.closeErr
}

type batch struct {
	x, y view.Vector[float64]
	rows int
}

func (d *Dataset) contiguous(start, end int) (batch, error) {
	if start < 0 || end > d.rows || start >= end {
		return batch{}, learning.ErrDimension
	}
	x, err := d.x.Slice(start*d.inputs, end*d.inputs)
	if err != nil {
		return batch{}, err
	}
	y, err := d.y.Slice(start*d.outputs, end*d.outputs)
	if err != nil {
		return batch{}, err
	}
	return batch{x, y, end - start}, nil
}

// gatherer reuses resident batch and index storage. Only shuffled indices,
// not samples or targets, cross the host/device boundary between batches.
type gatherer struct {
	w       *resident.Workspace
	x, y    view.Vector[float64]
	indices view.Vector[int32]
	host    []int32
}

func newGatherer(ctx context.Context, d *Dataset, size int) (g *gatherer, err error) {
	if d.x.Len() > math.MaxInt32 || d.y.Len() > math.MaxInt32 {
		return nil, learning.ErrDimension
	}
	w, err := resident.New(ctx, d.w.Exec)
	if err != nil {
		return nil, err
	}
	a := &gatherer{w: w}
	defer func() {
		if err != nil {
			err = errors.Join(err, w.Close())
		}
	}()
	a.x, err = resident.Alloc[float64](ctx, w, size*d.inputs)
	if err != nil {
		return nil, err
	}
	a.y, err = resident.Alloc[float64](ctx, w, size*d.outputs)
	if err != nil {
		return nil, err
	}
	n := size * max(d.inputs, d.outputs)
	a.indices, err = resident.Alloc[int32](ctx, w, n)
	if err != nil {
		return nil, err
	}
	a.host = make([]int32, n)
	return a, nil
}
func (g *gatherer) gather(ctx context.Context, d *Dataset, rows []int) (batch, error) {
	gather := func(dst, src view.Vector[float64], cols int) (view.Vector[float64], error) {
		n := len(rows) * cols
		for i, r := range rows {
			for j := 0; j < cols; j++ {
				g.host[i*cols+j] = int32(r*cols + j)
			}
		}
		indices, err := g.indices.Slice(0, n)
		if err != nil {
			return view.Vector[float64]{}, err
		}
		if err = resident.Write(ctx, g.w, indices, g.host[:n]); err != nil {
			return view.Vector[float64]{}, err
		}
		v, err := dst.Slice(0, n)
		if err != nil {
			return v, err
		}
		err = vector.Float64().Gather(ctx, g.w.Exec, v, src, indices)
		return v, err
	}
	x, err := gather(g.x, d.x, d.inputs)
	if err != nil {
		return batch{}, err
	}
	y, err := gather(g.y, d.y, d.outputs)
	if err != nil {
		return batch{}, err
	}
	return batch{x, y, len(rows)}, nil
}
