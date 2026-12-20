package nn_test

import (
	"context"
	"math"
	"testing"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/checkpoint"
	"go-toolkit/algo/learning/nn/layer/dropout"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/layer/normalization"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/tensor"
)

func TestPhase5ComputeAndContinuation(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			t.Run("RowsAndMaps", func(t *testing.T) {
				typedRows[float64](t, e, tensor.Float64(), 1e-10)
				typedRows[float32](t, e, tensor.Float32(), 1e-5)
			})
			t.Run("Continuation", func(t *testing.T) { continuation(t, e) })
		})
	}
}
func typedRows[T tensor.Real](t *testing.T, e *compute.Execution, o tensor.Operations[T], tol float64) {
	ctx := context.Background()
	w := must(resident.New(ctx, e))
	defer func() { check(t, w.Close()) }()
	const cols = 257
	const rows = 3
	x := make([]T, rows*cols)
	g := make([]T, len(x))
	for i := range x {
		x[i] = T(math.Sin(float64(i)*.07) * 5)
		g[i] = T(math.Cos(float64(i) * .13))
	}
	a := must(resident.Upload(ctx, w, x))
	up := must(resident.Upload(ctx, w, g))
	d := must(resident.Alloc[T](ctx, w, len(x)))
	back := must(resident.Alloc[T](ctx, w, len(x)))
	host := func(z []T) []float64 {
		out := make([]float64, len(z))
		for i, v := range z {
			out[i] = float64(v)
		}
		return out
	}
	for _, kind := range []tensor.RowKind{tensor.LogSoftmax, tensor.LayerNorm, tensor.RMSNorm} {
		check(t, o.Rows(ctx, e, d, a, cols, kind, T(1e-5)))
		got := host(must(resident.Download(ctx, w, d)))
		want := make([]float64, len(x))
		wantGrad := make([]float64, len(x))
		for r := 0; r < rows; r++ {
			offset := r * cols
			var mean, sum float64
			for j := 0; j < cols; j++ {
				mean += float64(x[offset+j]) / cols
				sum += float64(g[offset+j])
			}
			if kind == tensor.LogSoftmax {
				var total float64
				for j := 0; j < cols; j++ {
					total += math.Exp(float64(x[offset+j]))
				}
				for j := 0; j < cols; j++ {
					i := offset + j
					want[i] = float64(x[i]) - math.Log(total)
					wantGrad[i] = float64(g[i]) - math.Exp(want[i])*sum
				}
			} else {
				if kind == tensor.RMSNorm {
					mean = 0
					sum = 0
				}
				var varSum, dot float64
				for j := 0; j < cols; j++ {
					v := float64(x[offset+j]) - mean
					varSum += v * v / cols
				}
				inv := 1 / math.Sqrt(varSum+float64(T(1e-5)))
				for j := 0; j < cols; j++ {
					i := offset + j
					want[i] = (float64(x[i]) - mean) * inv
					dot += float64(g[i]) * want[i] / cols
				}
				for j := 0; j < cols; j++ {
					i := offset + j
					wantGrad[i] = inv * (float64(g[i]) - sum/cols - want[i]*dot)
				}
			}
		}
		near(t, got, want, tol)
		src := a
		if kind == tensor.LogSoftmax {
			src = d
		}
		check(t, o.RowsBackward(ctx, e, back, src, up, cols, kind, T(1e-5)))
		near(t, host(must(resident.Download(ctx, w, back))), wantGrad, tol*5)
	}
	// Deliberately invalid map indices and reverse ranges have defined safe
	// semantics, not unguarded device accesses. Output aliasing is rejected.
	src := must(resident.Upload(ctx, w, []T{3, 5, 7}))
	dst := must(resident.Alloc[T](ctx, w, 4))
	ids := must(resident.Upload(ctx, w, []int32{1, -1, 88, 0}))
	check(t, o.Map(ctx, e, dst, src, ids))
	near(t, host(must(resident.Download(ctx, w, dst))), []float64{5, 0, 0, 3}, 0)
	off := must(resident.Upload(ctx, w, []int32{-8, 2, 2, 100}))
	ids = must(resident.Upload(ctx, w, []int32{0, 3, -8, 2}))
	check(t, o.MapAdjoint(ctx, e, src, dst, off, ids))
	near(t, host(must(resident.Download(ctx, w, src))), []float64{11, 5, 7}, 0)
	same := must(resident.Upload(ctx, w, []int32{0, 1, 2}))
	wantErr(t, o.Map(ctx, e, src, src, same), tensor.ErrShape)
}
func continuation(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	mk := func(seed int64) (*model.Sequential, *training.Trainer) {
		m := must(model.NewSequential(ctx, e, 2, seed, normalization.BatchNorm(normalization.BatchOptions{}), dropout.New(.25), linear.New(1, linear.Options{})))
		t.Cleanup(func() { check(t, m.Close()) })
		tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .01}))
		t.Cleanup(func() { check(t, tr.Close()) })
		return m, tr
	}
	m, tr := mk(123)
	copyM, copyT := mk(345)
	d := must(training.NewDataset(ctx, e, mat(4, 2, []float64{1, 2, 3, 4, 5, 6, 7, 8}), mat(4, 1, []float64{1, 2, 3, 4}), loss.SquaredError))
	t.Cleanup(func() { check(t, d.Close()) })
	for i := 0; i < 3; i++ {
		must(tr.Step(ctx, d))
	}
	s := must(checkpoint.Capture(ctx, m, tr))
	check(t, s.Apply(ctx, copyM, copyT))
	l1, l2 := must(tr.Step(ctx, d)), must(copyT.Step(ctx, d))
	near(t, []float64{l1}, []float64{l2}, 1e-12)
	near(t, must(m.Parameters().Values(ctx)), must(copyM.Parameters().Values(ctx)), 1e-12)
	near(t, must(m.State(ctx))[0].Values, must(copyM.State(ctx))[0].Values, 1e-12)
	// A failed backward must not commit staged running statistics.
	old := must(m.State(ctx))[0].Values
	a := must(ad.New(ctx, e))
	x := must(a.Input(ctx, 2, 2, []float64{100, 200, 300, 400}, false))
	p := must(m.Forward(ctx, a, x, true))
	z := must(a.Sum(ctx, p.Output))
	bad := must(a.Log(ctx, must(a.Constant(ctx, 1, 1, -1))))
	wantErr(t, a.Backward(ctx, must(a.Add(ctx, z, bad))), autodiff.ErrNonFinite)
	check(t, a.Close())
	near(t, must(m.State(ctx))[0].Values, old, 0)
}
