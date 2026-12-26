package training

import (
	"context"
	"errors"
	"math"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/model"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

// Trainer owns optimizer history and one resident flat gradient buffer, but
// borrows the model. Never run multiple trainers or inference concurrently
// with model updates. Close Trainer before closing the model/device.
type Trainer struct {
	m         *model.Sequential
	w         *resident.Workspace
	optimizer *stochastic.Resident
	gradient  view.Vector[float64]
	tape      *ad.Tape
	closed    bool
	closeErr  error
}

func New(ctx context.Context, m *model.Sequential, c stochastic.Config) (result *Trainer, err error) {
	if err = check.Context(ctx); err != nil {
		return nil, err
	}
	e := m.Execution()
	if e == nil {
		return nil, compute.ErrInvalidExecution
	}
	if m.Parameters().Len() == 0 {
		return nil, learning.ErrDimension
	}
	w, err := resident.New(ctx, e)
	if err != nil {
		return nil, err
	}
	t := &Trainer{m: m, w: w}
	defer func() {
		if err != nil {
			err = errors.Join(err, t.Close())
		}
	}()
	t.gradient, err = resident.Alloc[float64](ctx, w, m.Parameters().Len())
	if err != nil {
		return nil, err
	}
	t.optimizer, err = stochastic.NewResident(ctx, e, t.gradient.Len(), c)
	if err != nil {
		return nil, err
	}
	return t, nil
}
func (t *Trainer) Model() *model.Sequential {
	if t == nil || t.closed {
		return nil
	}
	return t.m
}
func (t *Trainer) Steps() uint64 {
	if t == nil || t.optimizer == nil {
		return 0
	}
	return t.optimizer.Steps()
}
func (t *Trainer) Close() error {
	if t == nil {
		return nil
	}
	if t.closed {
		return t.closeErr
	}
	t.closed = true
	if t.tape != nil {
		t.closeErr = errors.Join(t.closeErr, t.tape.Close())
		t.tape = nil
	}
	if t.optimizer != nil {
		t.closeErr = errors.Join(t.closeErr, t.optimizer.Close())
	}
	if t.w != nil {
		t.closeErr = errors.Join(t.closeErr, t.w.Close())
	}
	t.gradient = view.Vector[float64]{}
	return t.closeErr
}
func (t *Trainer) check(ctx context.Context, d *Dataset) error {
	if err := check.Context(ctx); err != nil {
		return err
	}
	if t == nil || t.closed || t.m.Execution() == nil {
		return compute.ErrClosed
	}
	if d == nil || d.closed || d.w == nil {
		return compute.ErrClosed
	}
	if t.m.Execution().Device() != d.w.Exec.Device() {
		return view.ErrDeviceMismatch
	}
	if d.inputs != t.m.InputSize() || d.outputs != t.m.OutputSize() {
		return learning.ErrDimension
	}
	return nil
}

// Step performs one full-batch validated optimizer update, returning
// the pre-update mean objective. Only the scalar loss/status is downloaded.
func (t *Trainer) Step(ctx context.Context, d *Dataset) (float64, error) {
	if err := t.check(ctx, d); err != nil {
		return 0, err
	}
	b, err := d.contiguous(0, d.rows)
	if err != nil {
		return 0, err
	}
	return t.run(ctx, b, d.objective, true)
}
func (t *Trainer) run(ctx context.Context, b batch, objective loss.Kind, train bool) (value float64, err error) {
	m := t.m
	if t.tape == nil {
		t.tape, err = ad.New(ctx, m.Execution())
	} else {
		err = t.tape.Reset(ctx)
	}
	if err != nil {
		if t.tape != nil {
			err = errors.Join(err, t.tape.Close())
			t.tape = nil
		}
		return 0, err
	}
	tape := t.tape
	defer func() {
		if err != nil {
			err = errors.Join(err, tape.Close())
			t.tape = nil
		}
	}()
	if err = tape.SetSeed(ctx, m.TrainingSeed(t.Steps())); err != nil {
		return 0, err
	}
	x, err := tape.Borrow(ctx, b.rows, m.InputSize(), b.x, false)
	if err != nil {
		return 0, err
	}
	y, err := tape.Borrow(ctx, b.rows, m.OutputSize(), b.y, false)
	if err != nil {
		return 0, err
	}
	pass, err := m.Forward(ctx, tape, x, train)
	if err != nil {
		return 0, err
	}
	z, err := objective.Tensor(ctx, tape, y, pass.Output)
	if err != nil {
		return 0, err
	}
	if train {
		if err = tape.Backward(ctx, z); err != nil {
			return 0, err
		}
	}
	vals, err := tape.Values(ctx, z)
	if err != nil {
		return 0, err
	}
	if len(vals) != 1 || !check.Finite(vals[0]) {
		return 0, learning.ErrNonFinite
	}
	if train {
		if err = tape.CopyGradients(ctx, t.gradient, pass.Parameters); err != nil {
			return 0, err
		}
		p, err := m.Parameters().Flat()
		if err != nil {
			return 0, err
		}
		m.Parameters().MarkUpdated()
		if err = t.optimizer.Step(ctx, p, t.gradient); err != nil {
			return 0, err
		}
	}
	return vals[0], nil
}

// FitOptions selects seeded row shuffling and batch size. Zero epochs
// means one; zero batch size means all rows. A final short batch is kept.
// Validation is optional and is evaluated after each completed epoch.
// StopLoss > 0 stops at an epoch boundary when its measured training loss
// (or validation loss when provided) is at or below the threshold.
type FitOptions struct {
	Epochs, BatchSize int
	Shuffle           bool
	Seed              int64
	Validation        *Dataset
	StopLoss          float64
	OnEpoch           func(EpochStats) error
}
type EpochStats struct {
	Epoch          int
	Steps          uint64
	Loss           float64
	HasValidation  bool
	ValidationLoss float64
}
type History struct {
	Epochs       []EpochStats
	StoppedEarly bool
}

// Fit keeps the dataset, parameters, gradients and optimizer state
// resident. Per-epoch permutations depend on Seed+epoch; full-batch
// shuffling is omitted. Returns completed epochs on errors; already
// committed batch updates are not rolled back.
func (t *Trainer) Fit(ctx context.Context, d *Dataset, o FitOptions) (history History, err error) {
	if err = t.check(ctx, d); err != nil {
		return history, err
	}
	if o.Epochs == 0 {
		o.Epochs = 1
	}
	if o.BatchSize == 0 {
		o.BatchSize = d.rows
	}
	if o.Epochs < 1 || o.BatchSize < 1 || !check.Finite(o.StopLoss) || o.StopLoss < 0 {
		return history, learning.ErrInvalidOption
	}
	size := min(o.BatchSize, d.rows)
	if o.Validation != nil {
		if err = t.check(ctx, o.Validation); err != nil {
			return history, err
		}
		if o.Validation.objective != d.objective {
			return history, learning.ErrInvalidOption
		}
	}
	var gather *gatherer
	if o.Shuffle && size < d.rows {
		gather, err = newGatherer(ctx, d, size)
		if err != nil {
			return history, err
		}
		defer func() { err = errors.Join(err, gather.w.Close()) }()
	}
	// Avoid unbounded preallocation for a caller-provided epoch count.
	for epoch := 0; epoch < o.Epochs; epoch++ {
		if err = ctx.Err(); err != nil {
			return history, err
		}
		var lossSum float64
		if gather == nil {
			for start := 0; start < d.rows; {
				end := start + min(size, d.rows-start)
				b, e := d.contiguous(start, end)
				if e != nil {
					return history, e
				}
				v, e := t.run(ctx, b, d.objective, true)
				if e != nil {
					return history, e
				}
				lossSum += v * (float64(b.rows) / float64(d.rows))
				start = end
			}
		} else {
			batches, e := data.Batches(d.rows, size, true, o.Seed+int64(epoch))
			if e != nil {
				return history, e
			}
			for _, idx := range batches {
				if err = ctx.Err(); err != nil {
					return history, err
				}
				b, e := gather.gather(ctx, d, idx)
				if e != nil {
					return history, e
				}
				v, e := t.run(ctx, b, d.objective, true)
				if e != nil {
					return history, e
				}
				lossSum += v * (float64(b.rows) / float64(d.rows))
			}
		}
		if !check.Finite(lossSum) {
			return history, learning.ErrNonFinite
		}
		stats := EpochStats{Epoch: epoch + 1, Steps: t.Steps(), Loss: lossSum}
		if o.Validation != nil {
			stats.HasValidation = true
			stats.ValidationLoss, err = t.Evaluate(ctx, o.Validation, size)
			if err != nil {
				return history, err
			}
		}
		history.Epochs = append(history.Epochs, stats)
		if o.OnEpoch != nil {
			if err = o.OnEpoch(stats); err != nil {
				return history, err
			}
		}
		measure := stats.Loss
		if stats.HasValidation {
			measure = stats.ValidationLoss
		}
		if o.StopLoss > 0 && measure <= o.StopLoss && epoch+1 < o.Epochs {
			history.StoppedEarly = true
			break
		}
	}
	return history, nil
}

// Evaluate returns the post-update objective with no optimizer mutation.
// Zero batch size means all samples; aggregation weights by row count.
func (t *Trainer) Evaluate(ctx context.Context, d *Dataset, batchSize int) (float64, error) {
	if err := t.check(ctx, d); err != nil {
		return 0, err
	}
	if batchSize == 0 {
		batchSize = d.rows
	}
	if batchSize < 1 {
		return 0, learning.ErrInvalidOption
	}
	sum := 0.0
	for start := 0; start < d.rows; {
		end := start + min(batchSize, d.rows-start)
		b, err := d.contiguous(start, end)
		if err != nil {
			return 0, err
		}
		v, err := t.run(ctx, b, d.objective, false)
		if err != nil {
			return 0, err
		}
		sum += v * (float64(b.rows) / float64(d.rows))
		start = end
	}
	if math.IsNaN(sum) || math.IsInf(sum, 0) {
		return 0, learning.ErrNonFinite
	}
	return sum, nil
}
