package nn_test

import (
	"context"
	"math"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/checkpoint"
	"go-toolkit/algo/learning/nn/layer/attention"
	"go-toolkit/algo/learning/nn/layer/convolution"
	"go-toolkit/algo/learning/nn/layer/dropout"
	"go-toolkit/algo/learning/nn/layer/embedding"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/layer/normalization"
	"go-toolkit/algo/learning/nn/layer/pooling"
	"go-toolkit/algo/learning/nn/layer/recurrent"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
)

func TestPhase5Backends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			t.Run("Tensor", func(t *testing.T) { tensorCase(t, e) })
			t.Run("ConvolutionPooling", func(t *testing.T) { spatialCase(t, e) })
			t.Run("Normalization", func(t *testing.T) { normalizationCase(t, e) })
			t.Run("BatchNormCheckpoint", func(t *testing.T) { batchCase(t, e) })
			t.Run("DropoutReset", func(t *testing.T) { dropoutCase(t, e) })
			t.Run("Float32", func(t *testing.T) { float32Case(t, e) })
			t.Run("Attention", func(t *testing.T) { attentionCase(t, e) })
			t.Run("Gradients", func(t *testing.T) { layerGradients(t, e) })
			t.Run("TrainCNN", func(t *testing.T) { trainCNN(t, e) })
		})
	}
}
func tapeFor(t testing.TB, e *compute.Execution) *ad.Tape {
	t.Helper()
	a := must(ad.New(context.Background(), e))
	t.Cleanup(func() { check(t, a.Close()) })
	return a
}
func tensorCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	x := must(a.InputND(ctx, descriptor.Shape{2, 1, 3}, []float64{1, 2, 3, 4, 5, 6}, true))
	y := must(a.InputND(ctx, descriptor.Shape{1, 4, 1}, []float64{10, 20, 30, 40}, true))
	z := must(a.AddND(ctx, x, y))
	if z.Rank() != 3 || z.Shape()[1] != 4 {
		t.Fatal(z.Shape())
	}
	p := must(a.PermuteND(ctx, z, 1, 0, 2))
	v := must(a.Values(ctx, p.Tensor()))
	near(t, v, []float64{11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 31, 32, 33, 34, 35, 36, 41, 42, 43, 44, 45, 46}, 0)
	sum := must(a.SumAxisND(ctx, z, 1, false))
	near(t, must(a.Values(ctx, sum.Tensor())), []float64{104, 108, 112, 116, 120, 124}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, sum.Tensor()))))
	near(t, must(a.Gradients(ctx, x.Tensor())), []float64{4, 4, 4, 4, 4, 4}, 1e-12)
	near(t, must(a.Gradients(ctx, y.Tensor())), []float64{6, 6, 6, 6}, 1e-12)
	_, err := a.PermuteND(ctx, z, 1, 1, 0)
	wantErr(t, err, autodiff.ErrDimension)
	_, err = a.BroadcastND(ctx, x, 1, 1, 3)
	wantErr(t, err, autodiff.ErrDimension)
	w := must(a.Input(ctx, 3, 2, []float64{1, 2, 3, 4, 5, 6}, true))
	emb := must(embedding.Lookup(ctx, a, w, []int{2, 0, 2, 1}, 2, 2))
	near(t, must(a.Values(ctx, emb)), []float64{5, 6, 1, 2, 5, 6, 3, 4}, 0)
	check(t, a.Backward(ctx, must(a.Sum(ctx, emb))))
	near(t, must(a.Gradients(ctx, w)), []float64{1, 1, 1, 1, 2, 2}, 1e-12)
	// Broadcasted batched GEMM and its gradient into shared weights.
	bx := must(a.InputND(ctx, descriptor.Shape{2, 1, 2}, []float64{1, 2, 3, 4}, true))
	bw := must(a.InputND(ctx, descriptor.Shape{2, 1}, []float64{5, 6}, true))
	bz := must(a.MatMulND(ctx, bx, bw))
	near(t, must(a.Values(ctx, bz.Tensor())), []float64{17, 39}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, bz.Tensor()))))
	near(t, must(a.Gradients(ctx, bw.Tensor())), []float64{4, 6}, 1e-12)
	// All-pad mapping must produce zero and no input gradient.
	zero := must(a.Remap(ctx, w, 1, 2, []int32{-1, -1}))
	check(t, a.Backward(ctx, must(a.Sum(ctx, zero))))
	near(t, must(a.Gradients(ctx, w)), make([]float64, 6), 0)
}
func spatialCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	x := must(a.Input(ctx, 1, 9, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, true))
	w := must(a.Input(ctx, 4, 1, []float64{1, 0, 0, -1}, true))
	c := convolution.New2D(convolution.Image{Height: 3, Width: 3, Channels: 1}, convolution.Options{Window: convolution.Window{Height: 2, Width: 2}, OutChannels: 1, NoBias: true})
	z := must(c.Forward(ctx, a, x, []ad.Tensor{w}, true))
	near(t, must(a.Values(ctx, z)), []float64{-4, -4, -4, -4}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, w)), []float64{12, 16, 24, 28}, 1e-12)
	near(t, must(a.Gradients(ctx, x)), []float64{1, 1, 0, 1, 0, -1, 0, -1, -1}, 1e-12)
	p := pooling.New2D(pooling.Image{Height: 3, Width: 3, Channels: 1}, pooling.Window{Height: 2, Width: 2}, pooling.Max)
	z = must(p.Forward(ctx, a, x, nil, true))
	near(t, must(a.Values(ctx, z)), []float64{5, 6, 8, 9}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, x)), []float64{0, 0, 0, 0, 1, 1, 0, 1, 1}, 1e-12)
	neg := must(a.Input(ctx, 1, 3, []float64{-2, -2, -3}, true))
	p = pooling.New1D(3, 1, 2, 1, pooling.Max)
	z = must(p.Forward(ctx, a, neg, nil, true))
	near(t, must(a.Values(ctx, z)), []float64{-2, -2}, 0)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, neg)), []float64{1, 1, 0}, 0)
	p = pooling.New1D(3, 1, 2, 1, pooling.Average)
	z = must(p.Forward(ctx, a, neg, nil, true))
	near(t, must(a.Values(ctx, z)), []float64{-2, -2.5}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, neg)), []float64{.5, 1, .5}, 1e-12)
	// Stride, symmetric padding, dilation, two channels, two batches.
	c = convolution.New1D(4, 2, 2, 2, 1, 2, 1, true)
	tx := must(a.Input(ctx, 2, 8, []float64{1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60, 7, 70, 8, 80}, true))
	tw := must(a.Input(ctx, 4, 1, []float64{1, 0, 1, 0}, true))
	z = must(c.Forward(ctx, a, tx, []ad.Tensor{tw}, true))
	near(t, must(a.Values(ctx, z)), []float64{2, 6, 6, 14}, 1e-12)
}
func normalizationCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	x := must(a.Input(ctx, 2, 3, []float64{1, 2, 3, 4, 4, 4}, true))
	z := must(a.NormalizeRows(ctx, x, 1e-5, false))
	k := 1 / math.Sqrt(2.0/3+1e-5)
	near(t, must(a.Values(ctx, z)), []float64{-k, 0, k, 0, 0, 0}, 1e-10)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, x)), make([]float64, 6), 1e-10)
	z = must(a.NormalizeRows(ctx, x, 1e-5, true))
	v := must(a.Values(ctx, z))
	near(t, v[:3], []float64{1 / math.Sqrt(14.0/3+1e-5), 2 / math.Sqrt(14.0/3+1e-5), 3 / math.Sqrt(14.0/3+1e-5)}, 1e-10)
	grouped := normalization.LayerNorm(normalization.Options{Features: 2, NoAffine: true})
	g := must(a.Input(ctx, 1, 4, []float64{1, 3, 100, 102}, true))
	out := must(grouped.Forward(ctx, a, g, nil, true))
	k2 := 1 / math.Sqrt(1+1e-5)
	near(t, must(a.Values(ctx, out)), []float64{-k2, k2, -k2, k2}, 1e-10)

}
func batchCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	spec := normalization.BatchNorm(normalization.BatchOptions{Momentum: 1})
	makeModel := func() *model.Sequential {
		m := must(model.NewSequential(ctx, e, 2, 42, spec))
		t.Cleanup(func() { check(t, m.Close()) })
		return m
	}
	m := makeModel()
	other := makeModel()
	a := tapeFor(t, e)
	x := must(a.Input(ctx, 2, 2, []float64{1, 2, 3, 6}, true))
	p := must(m.Forward(ctx, a, x, true))
	near(t, must(a.Values(ctx, p.Output)), []float64{-1 / math.Sqrt(1.00001), -2 / math.Sqrt(4.00001), 1 / math.Sqrt(1.00001), 2 / math.Sqrt(4.00001)}, 1e-10)
	check(t, a.Backward(ctx, must(a.Sum(ctx, p.Output))))
	state := must(m.State(ctx))
	near(t, state[0].Values, []float64{2, 4, 1, 4}, 1e-12)
	near(t, must(other.State(ctx))[0].Values, []float64{0, 0, 1, 1}, 0)
	snap := must(checkpoint.Capture(ctx, m, nil))
	check(t, snap.Apply(ctx, other, nil))
	inputs := mat(1, 2, []float64{3, 6})
	near(t, must(other.Predict(ctx, inputs)).Data(), must(m.Predict(ctx, inputs)).Data(), 1e-12)
	// Inference does not update running state. Malformed state is rejected before mutation.
	near(t, must(other.State(ctx))[0].Values, state[0].Values, 0)
	snap.States[0].Values[2] = -1
	wantErr(t, snap.Apply(ctx, other, nil), checkpoint.ErrLayout)
	near(t, must(other.State(ctx))[0].Values, state[0].Values, 0)
}
func dropoutCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	check(t, a.SetSeed(ctx, 77))
	x := must(a.Input(ctx, 1, 64, func() []float64 {
		v := make([]float64, 64)
		for i := range v {
			v[i] = 1
		}
		return v
	}(), true))
	z := must(a.Dropout(ctx, x, .5, true))
	v := must(a.Values(ctx, z))
	var zeros, twos int
	for _, p := range v {
		switch p {
		case 0:
			zeros++
		case 2:
			twos++
		default:
			t.Fatal(p)
		}
	}
	if zeros == 0 || twos == 0 {
		t.Fatal(v)
	}
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, x)), v, 0)
	check(t, a.Reset(ctx))
	wantErr(t, a.Validate(ctx, x), autodiff.ErrForeignValue)
	check(t, a.SetSeed(ctx, 77))
	x = must(a.Constant(ctx, 1, 64, 1))
	z = must(a.Dropout(ctx, x, .5, true))
	near(t, must(a.Values(ctx, z)), v, 0)
	z = must(a.Dropout(ctx, x, .5, false))
	for _, v := range must(a.Values(ctx, z)) {
		if v != 1 {
			t.Fatal(v)
		}
	}
}
func float32Case(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := must(ad.NewFloat32(ctx, e))
	defer func() { check(t, a.Close()) }()
	x := must(a.Input(ctx, 2, 2, []float32{1, 2, 3, 4}, true))
	w := must(a.Input(ctx, 2, 1, []float32{.5, -1}, true))
	z := must(a.MatMul(ctx, x, w))
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	got := must(a.Gradients(ctx, w))
	if got[0] != 4 || got[1] != 6 {
		t.Fatal(got)
	}
	z = must(a.LogSoftmaxRows(ctx, x))
	v := must(a.Values(ctx, z))
	if math.Abs(float64(v[0])+1.3132616875) > 1e-6 {
		t.Fatal(v)
	}
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	g := must(a.Gradients(ctx, x))
	if math.Abs(float64(g[0])-.462117157) > 1e-6 {
		t.Fatal(g)
	}
	check(t, a.Reset(ctx))
	wantErr(t, a.Validate(ctx, x), autodiff.ErrForeignValue)
}
func attentionCase(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	q := must(a.Constant(ctx, 2, 1, 0))
	k := must(a.Constant(ctx, 2, 1, 0))
	v := must(a.Input(ctx, 2, 1, []float64{2, 4}, true))
	z := must(attention.ScaledDotProduct(ctx, a, q, k, v, false))
	near(t, must(a.Values(ctx, z)), []float64{3, 3}, 1e-12)
	z = must(attention.ScaledDotProduct(ctx, a, q, k, v, true))
	near(t, must(a.Values(ctx, z)), []float64{2, 3}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, z))))
	near(t, must(a.Gradients(ctx, v)), []float64{1.5, .5}, 1e-12)
}
func layerGradients(t *testing.T, e *compute.Execution) {
	tests := []struct {
		name  string
		layer model.Layer
		input int
	}{
		{"Conv2D", convolution.New2D(convolution.Image{Height: 2, Width: 3, Channels: 1}, convolution.Options{Window: convolution.Window{Height: 2, Width: 2, PadWidth: 1}, OutChannels: 2}), 6},
		{"LayerNorm", normalization.LayerNorm(normalization.Options{}), 3},
		{"RMSNorm", normalization.RMSNorm(normalization.Options{}), 3},
		{"RNN", recurrent.New(recurrent.RNN, recurrent.Options{Steps: 3, InputSize: 2, HiddenSize: 2, ReturnSequences: true}), 6},
		{"GRU", recurrent.New(recurrent.GRU, recurrent.Options{Steps: 3, InputSize: 2, HiddenSize: 2}), 6},
		{"LSTM", recurrent.New(recurrent.LSTM, recurrent.Options{Steps: 3, InputSize: 2, HiddenSize: 2}), 6},
		{"MultiHead", attention.New(attention.Options{Tokens: 2, Features: 4, Heads: 2}), 8},
		{"CausalMultiHead", attention.New(attention.Options{Tokens: 2, Features: 4, Heads: 2, Causal: true}), 8},
	}
	for _, c := range tests {
		t.Run(c.name, func(t *testing.T) {
			ctx := context.Background()
			m := must(model.NewSequential(ctx, e, c.input, 31, c.layer))
			defer func() { check(t, m.Close()) }()
			a := must(ad.New(ctx, e))
			defer func() { check(t, a.Close()) }()
			data := make([]float64, 2*c.input)
			for i := range data {
				data[i] = math.Sin(float64(i+1) * .7)
			}
			x := must(a.Input(ctx, 2, c.input, data, true))
			pass := must(m.Forward(ctx, a, x, true))
			sq := must(a.Square(ctx, pass.Output))
			check(t, a.Backward(ctx, must(a.Sum(ctx, sq))))
			dx := must(a.Gradients(ctx, x))
			var dw []float64
			for _, p := range pass.Parameters {
				dw = append(dw, must(a.Gradients(ctx, p))...)
			}
			check(t, a.Close())
			eval := func() float64 {
				z := must(m.Predict(ctx, mat(2, c.input, data)))
				var s float64
				for _, v := range z.Data() {
					s += v * v
				}
				return s
			}
			const h = 1e-5
			for _, i := range []int{0, c.input - 1, len(data) - 1} {
				old := data[i]
				data[i] = old + h
				plus := eval()
				data[i] = old - h
				minus := eval()
				data[i] = old
				near(t, []float64{dx[i]}, []float64{(plus - minus) / (2 * h)}, 5e-5)
			}
			values := must(m.Parameters().Values(ctx))
			// Check one parameter from each logical weight/bias matrix.
			for _, p := range m.Parameters().Layout() {
				i := p.Offset + p.Len()/2
				v := values[i]
				values[i] = v + h
				check(t, m.Parameters().Load(ctx, values))
				plus := eval()
				values[i] = v - h
				check(t, m.Parameters().Load(ctx, values))
				minus := eval()
				values[i] = v
				near(t, []float64{dw[i]}, []float64{(plus - minus) / (2 * h)}, 5e-5)
			}
		})
	}
}
func trainCNN(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	// Four small 2x2 images; classify whether the top row is active.
	// A 1x2 convolution followed by linear classification learns the pattern.
	conv := convolution.New2D(convolution.Image{Height: 2, Width: 2, Channels: 1}, convolution.Options{Window: convolution.Window{Height: 1, Width: 2}, OutChannels: 3})
	m := must(model.NewSequential(ctx, e, 4, 9, conv, activation.New(activation.Tanh), dropout.New(.05), linear.New(1, linear.Options{})))
	defer func() { check(t, m.Close()) }()
	x := mat(4, 4, []float64{0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0})
	y := mat(4, 1, []float64{0, 0, 1, 1})
	d := must(training.NewDataset(ctx, e, x, y, loss.BinaryLogits))
	defer func() { check(t, d.Close()) }()
	tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .06}))
	defer func() { check(t, tr.Close()) }()
	hist := must(tr.Fit(ctx, d, training.FitOptions{Epochs: 100, BatchSize: 4, StopLoss: .025}))
	pred := must(m.PredictClasses(ctx, x, loss.BinaryLogits))
	for i, v := range pred {
		if v != int(y.At(i, 0)) {
			t.Fatal(pred)
		}
	}
	if len(hist.Epochs) == 0 || hist.Epochs[len(hist.Epochs)-1].Loss > .1 {
		t.Fatal(hist)
	}
	t.Logf("CNN loss %.6g -> %.6g (%d steps)", hist.Epochs[0].Loss, hist.Epochs[len(hist.Epochs)-1].Loss, tr.Steps())
	_, _, err := conv.Plan(5)
	wantErr(t, err, learning.ErrDimension)
}
