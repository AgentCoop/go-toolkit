package nn_test

import (
	"bytes"
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/checkpoint"
	"go-toolkit/algo/learning/nn/generation"
	"go-toolkit/algo/learning/nn/layer/composition"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/layer/normalization"
	"go-toolkit/algo/learning/nn/layer/position"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"math"
	"math/rand"
	"strings"
	"testing"
)

func phase11Options() model.TransformerOptions {
	return model.TransformerOptions{Vocabulary: 5, MaxTokens: 6, Features: 4, Heads: 2, Hidden: 8, Layers: 2, Position: position.Rotary, TieEmbeddings: true, Seed: 32}
}
func TestPhase11Backends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			t.Run("Graph", func(t *testing.T) { phase11Graph(t, e) })
			t.Run("Rotary", func(t *testing.T) { phase11Rotary(t, e) })
			t.Run("FiniteDifference", func(t *testing.T) { phase11Gradient(t, e) })
			t.Run("CacheAndCausality", func(t *testing.T) { phase11Cache(t, e) })
			t.Run("Training", func(t *testing.T) { phase11Training(t, e) })
		})
	}
}
func phase11Graph(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	g := composition.NewGraph([]composition.Node{
		{Name: "branch", Inputs: []string{composition.Input}, Layer: linear.New(2, linear.Options{NoBias: true})},
		{Name: "residual", Inputs: []string{composition.Input, "branch"}, Merge: composition.Add},
		{Name: "output", Inputs: []string{composition.Input, "residual"}, Merge: composition.Concat},
	}, "output")
	m := must(model.NewSequential(ctx, e, 2, 1, g))
	defer m.Close()
	check(t, m.Parameters().Load(ctx, []float64{2, 0, 0, 3}))
	x := must(a.Input(ctx, 1, 2, []float64{1, 2}, true))
	p := must(m.Forward(ctx, a, x, true))
	near(t, must(a.Values(ctx, p.Output)), []float64{1, 2, 3, 8}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, p.Output))))
	near(t, must(a.Gradients(ctx, x)), []float64{4, 5}, 1e-12)
	bad := composition.NewGraph([]composition.Node{{Name: "self", Inputs: []string{"self"}}}, "self")
	_, _, err := bad.Plan(2)
	wantErr(t, err, learning.ErrInvalidOption)
	// Graphs bind nested stateful layers independently and preserve state.
	r := composition.Residual(normalization.BatchNorm(normalization.BatchOptions{Momentum: 1}))
	first := must(model.NewSequential(ctx, e, 2, 1, r))
	defer first.Close()
	second := must(model.NewSequential(ctx, e, 2, 1, r))
	defer second.Close()
	check(t, a.Reset(ctx))
	rows := must(a.Input(ctx, 2, 2, []float64{1, 2, 3, 6}, true))
	pass := must(first.Forward(ctx, a, rows, true))
	check(t, a.Backward(ctx, must(a.Sum(ctx, pass.Output))))
	near(t, must(first.State(ctx))[0].Values, []float64{4, 2, 4, 1, 4}, 1e-12)
	near(t, must(second.State(ctx))[0].Values, []float64{4, 0, 0, 1, 1}, 1e-12)
	snap := must(checkpoint.Capture(ctx, first, nil))
	check(t, snap.Apply(ctx, second, nil))
	near(t, must(second.State(ctx))[0].Values, must(first.State(ctx))[0].Values, 0)
}
func phase11Gradient(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	o := phase11Options()
	o.Layers = 1
	m := must(model.NewDecoder(ctx, e, o))
	defer m.Close()
	a := tapeFor(t, e)
	ids := []int{1, 2, 3}
	targets := []int{2, 3, 4}
	pass := must(m.Forward(ctx, a, ids, 1, 3, true))
	loss := must(training.TokenCrossEntropy(ctx, a, pass.Output, targets))
	check(t, a.Backward(ctx, loss))
	base := must(m.Parameters().Values(ctx))
	lossAt := func(params []float64) float64 {
		check(t, m.Parameters().Load(ctx, params))
		logits := must(m.Predict(ctx, ids, 1, 3))
		sum := 0.
		for i, y := range targets {
			row := logits[i*o.Vocabulary : (i+1)*o.Vocabulary]
			z := 0.
			for _, v := range row {
				z += math.Exp(v)
			}
			sum += math.Log(z) - row[y]
		}
		return sum / float64(len(targets))
	}
	const h = 1e-5
	for i, s := range m.Parameters().Layout() {
		if s.Name != "embedding.token" && !strings.HasSuffix(s.Name, "qkv_weight") && !strings.HasSuffix(s.Name, "ffn.out.weight") {
			continue
		}
		j := s.Len() / 2
		grad := must(a.Gradients(ctx, pass.Parameters[i]))[j]
		p := append([]float64(nil), base...)
		p[s.Offset+j] += h
		high := lossAt(p)
		p[s.Offset+j] -= 2 * h
		low := lossAt(p)
		near(t, []float64{grad}, []float64{(high - low) / (2 * h)}, 5e-6)
	}
	check(t, m.Parameters().Load(ctx, base))
}
func phase11Rotary(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	a := tapeFor(t, e)
	x := must(a.Input(ctx, 1, 4, []float64{1, 2, 3, 4}, true))
	y := must(position.Rotate(ctx, a, x, 2, 1, 10000))
	s, c := math.Sincos(1)
	near(t, must(a.Values(ctx, y)), []float64{c - 2*s, s + 2*c, 3*c - 4*s, 3*s + 4*c}, 1e-12)
	check(t, a.Backward(ctx, must(a.Sum(ctx, y))))
	near(t, must(a.Gradients(ctx, x)), []float64{c + s, c - s, c + s, c - s}, 1e-12)
}
func phase11Cache(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	for _, pos := range []position.Kind{position.Sinusoidal, position.Learned, position.Rotary, position.None} {
		o := phase11Options()
		o.Position = pos
		m := must(model.NewDecoder(ctx, e, o))
		c := must(m.NewKVCache(ctx))
		full := must(m.Predict(ctx, []int{1, 2, 3, 4}, 1, 4))
		altered := must(m.Predict(ctx, []int{1, 2, 0, 1}, 1, 4))
		near(t, full[:10], altered[:10], 1e-9)
		batch := must(m.Predict(ctx, []int{1, 2, 3, 4, 1, 2, 0, 1}, 2, 4))
		near(t, batch, append(append([]float64(nil), full...), altered...), 1e-9)
		got := must(m.Decode(ctx, c, []int{1, 2}))
		got = append(got, must(m.Decode(ctx, c, []int{3}))...)
		got = append(got, must(m.Decode(ctx, c, []int{4}))...)
		near(t, got, full, 1e-9)
		_, err := m.Decode(ctx, c, []int{0, 1, 2})
		wantErr(t, err, learning.ErrDimension)
		if c.Len() != 4 {
			t.Fatal("failed decode mutated cache")
		}
		check(t, c.Reset())
		near(t, must(m.Decode(ctx, c, []int{1, 2, 3, 4})), full, 1e-9)
		check(t, m.Parameters().Load(ctx, must(m.Parameters().Values(ctx))))
		_, err = m.Decode(ctx, c, []int{0})
		wantErr(t, err, model.ErrStaleCache)
		if c.Len() != 4 {
			t.Fatal("stale cache changed")
		}
		check(t, c.Reset())
		near(t, must(m.Decode(ctx, c, []int{1, 2, 3, 4})), full, 1e-9)
		check(t, c.Close())
		check(t, m.Close())
	}
	o := phase11Options()
	m := must(model.NewEncoder(ctx, e, o))
	defer m.Close()
	if len(must(m.Encode(ctx, []int{1, 2}, 1, 2))) != 8 {
		t.Fatal("encoder dimensions")
	}
	_, err := m.NewKVCache(ctx)
	wantErr(t, err, learning.ErrInvalidOption)
}
func phase11Training(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	o := phase11Options()
	o.Layers = 1
	a := must(model.NewDecoder(ctx, e, o))
	defer a.Close()
	b := must(model.NewDecoder(ctx, e, o))
	defer b.Close()
	c := must(model.NewDecoder(ctx, e, o))
	defer c.Close()
	opt := training.TokenTrainerOptions{Optimizer: stochastic.Config{Kind: stochastic.Adam, LearningRate: .02}, Schedule: training.Schedule{Kind: training.WarmupCosine, WarmupSteps: 2, TotalSteps: 60}}
	ta := must(training.NewTokenTrainer(ctx, a, opt))
	defer ta.Close()
	tb := must(training.NewTokenTrainer(ctx, b, opt))
	defer tb.Close()
	mixed := opt
	mixed.Precision = training.MixedFloat32
	mixed.LossScale = 128
	tc := must(training.NewTokenTrainer(ctx, c, mixed))
	defer tc.Close()
	all := training.TokenBatch{IDs: []int{0, 1, 2, 1, 2, 3}, Targets: []int{1, 2, 3, -1, 3, 4}, Batch: 2, Tokens: 3}
	one := training.TokenBatch{IDs: all.IDs[:3], Targets: all.Targets[:3], Batch: 1, Tokens: 3}
	two := training.TokenBatch{IDs: all.IDs[3:], Targets: all.Targets[3:], Batch: 1, Tokens: 3}
	la := must(ta.Step(ctx, all))
	lb := must(tb.StepAccumulated(ctx, one, two))
	lc := must(tc.StepAccumulated(ctx, one, two))
	near(t, []float64{lb, lc}, []float64{la, la}, 2e-5)
	near(t, must(b.Parameters().Values(ctx)), must(a.Parameters().Values(ctx)), 1e-8)
	near(t, must(c.Parameters().Values(ctx)), must(a.Parameters().Values(ctx)), 2e-3)
	if tb.Steps() != 1 || tc.Steps() != 1 {
		t.Fatal("microbatches must commit once")
	}
	// Snapshot and resume with the same model and optimizer history.
	var buf bytes.Buffer
	check(t, checkpoint.SaveTransformer(ctx, &buf, a, ta))
	check(t, checkpoint.LoadTransformer(ctx, &buf, b, tb))
	l2 := must(ta.Step(ctx, all))
	near(t, []float64{must(tb.Step(ctx, all))}, []float64{l2}, 1e-10)
	near(t, must(a.Parameters().Values(ctx)), must(b.Parameters().Values(ctx)), 1e-10)
	// A few steps exercise optimization and require a decreasing loss.
	last := l2
	for i := 0; i < 8; i++ {
		last = must(ta.Step(ctx, all))
	}
	if !(last < la) {
		t.Fatalf("training did not improve: %g -> %g", la, last)
	}
	bad := all
	bad.Targets = []int{-1, -1, -1, -1, -1, -1}
	step := ta.Steps()
	_, err := ta.Step(ctx, bad)
	wantErr(t, err, learning.ErrDimension)
	if ta.Steps() != step {
		t.Fatal("invalid batch advanced optimizer")
	}
	gen := must(generation.Generate(ctx, c, []int{0, 1}, generation.Options{Sampling: generation.Sampling{Temperature: .8, TopK: 3, TopP: .9}, MaxNewTokens: 2, Seed: 5}))
	if len(gen) != 4 || gen[0] != 0 || gen[1] != 1 {
		t.Fatal(gen)
	}
}
func TestPhase11SamplingAndSchedule(t *testing.T) {
	logits := []float64{1, 4, 3, 4}
	if id := must(generation.Sample(logits, generation.Sampling{}, nil)); id != 1 {
		t.Fatal(id)
	}
	r := rand.New(rand.NewSource(42))
	for i := 0; i < 20; i++ {
		id := must(generation.Sample(logits, generation.Sampling{Temperature: 1, TopK: 2}, r))
		if id != 1 && id != 3 {
			t.Fatal(id)
		}
	}
	if id := must(generation.Sample(logits, generation.Sampling{Temperature: 1, TopP: .01}, r)); id != 1 {
		t.Fatal(id)
	}
	s := training.Schedule{Kind: training.WarmupCosine, WarmupSteps: 2, TotalSteps: 10, MinFactor: .1}
	near(t, []float64{must(s.Rate(1, 0)), must(s.Rate(1, 1)), must(s.Rate(1, 2)), must(s.Rate(1, 6)), must(s.Rate(1, 10))}, []float64{.5, 1, 1, .55, .1}, 1e-12)
}
func BenchmarkPhase11(b *testing.B) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		b.Run(name, func(b *testing.B) { benchmarkPhase11(b, execution(b, gpu)) })
	}
}
func benchmarkPhase11(b *testing.B, e *compute.Execution) {
	ctx := context.Background()
	o := phase11Options()
	o.Layers = 1
	m := must(model.NewDecoder(ctx, e, o))
	defer m.Close()
	b.Run("FullSequence", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := m.Predict(ctx, []int{0, 1, 2, 3, 4}, 1, 5); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("CachedDecode", func(b *testing.B) {
		c := must(m.NewKVCache(ctx))
		defer c.Close()
		for i := 0; i < b.N; i++ {
			b.StopTimer()
			check(b, c.Reset())
			must(m.Decode(ctx, c, []int{0, 1, 2, 3}))
			b.StartTimer()
			must(m.Decode(ctx, c, []int{4}))
		}
	})
	for _, p := range []training.Precision{training.Float64, training.MixedFloat32} {
		name := "FP64"
		if p == training.MixedFloat32 {
			name = "MixedFP32"
		}
		b.Run(name, func(b *testing.B) {
			tr := must(training.NewTokenTrainer(ctx, m, training.TokenTrainerOptions{Precision: p, Optimizer: stochastic.Config{Kind: stochastic.Adam}}))
			defer tr.Close()
			batch := training.TokenBatch{IDs: []int{0, 1, 2}, Targets: []int{1, 2, 3}, Batch: 1, Tokens: 3}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				must(tr.Step(ctx, batch))
			}
		})
	}
}
