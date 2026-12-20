package nn_test

import (
	"bytes"
	"context"
	"errors"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/checkpoint"
	"go-toolkit/algo/learning/nn/initialization"
	"go-toolkit/algo/learning/nn/layer/linear"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/parameter"
	"go-toolkit/algo/learning/nn/training"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
	"go-toolkit/ds/matrix/dense"
)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
func check(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func wantErr(t testing.TB, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("got %v, want %v", err, want)
	}
}
func near(t testing.TB, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal(got, want)
	}
	for i, v := range got {
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v-want[i]) > tol*max(1, math.Abs(want[i])) {
			t.Fatalf("[%d] got %.15g want %.15g", i, v, want[i])
		}
	}
}
func execution(t testing.TB, gpu bool) *compute.Execution {
	t.Helper()
	ctx := context.Background()
	var rt *compute.Runtime
	var err error
	if gpu {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cuda.New()), compute.Options{}.WithKernels(cuda.Kernels()))
	} else {
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	}
	check(t, err)
	t.Cleanup(func() { check(t, rt.Close()) })
	devs, err := rt.Devices(ctx)
	if gpu && (errors.Is(err, backend.ErrUnavailable) || err == nil && len(devs) == 0) {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatal("CUDA required", err)
		}
		t.Skipf("CUDA unavailable: %v", err)
	}
	check(t, err)
	for _, d := range devs {
		if gpu && !d.HasFeature(device.Feature("cuda.numerical_ptx8.8")) {
			continue
		}
		return must(rt.Execution(must(rt.Open(ctx, d.ID))))
	}
	if gpu && os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") != "1" {
		t.Skip("CUDA numerical PTX unavailable")
	}
	t.Fatal("no eligible device")
	return nil
}
func mat(r, c int, x []float64) dense.Matrix[float64] { return must(dense.New(r, c, x)) }

func TestInitialization(t *testing.T) {
	for _, init := range []initialization.Initializer{initialization.XavierUniform, initialization.XavierNormal, initialization.HeUniform, initialization.HeNormal, initialization.LeCunNormal, initialization.Uniform(-2, 3), initialization.Normal(0, 1)} {
		a, b := make([]float64, 20), make([]float64, 20)
		check(t, initialization.Fill(init, rand.New(rand.NewSource(42)), 4, 5, a))
		check(t, initialization.Fill(init, rand.New(rand.NewSource(42)), 4, 5, b))
		near(t, a, b, 0)
	}
	a := make([]float64, 4)
	check(t, initialization.Fill(initialization.Ones, rand.New(rand.NewSource(1)), 2, 2, a))
	near(t, a, []float64{1, 1, 1, 1}, 0)
	wantErr(t, initialization.Fill(initialization.Uniform(2, 1), rand.New(rand.NewSource(1)), 2, 2, a), learning.ErrInvalidOption)
	wantErr(t, initialization.Fill(func(_ *rand.Rand, _, _ int, d []float64) error { d[0] = 1; return nil }, rand.New(rand.NewSource(1)), 2, 2, a), learning.ErrNonFinite)
}

func TestPhase4Backends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			t.Run("Model", func(t *testing.T) { checkModel(t, e) })
			t.Run("LossGradients", func(t *testing.T) { checkLoss(t, e) })
			t.Run("RegressionCheckpoint", func(t *testing.T) { checkRegression(t, e) })
			t.Run("XOR", func(t *testing.T) { checkXOR(t, e) })
			t.Run("Multiclass", func(t *testing.T) { checkMulticlass(t, e) })
		})
	}
}

func checkModel(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	m := must(model.NewSequential(ctx, e, 2, 42, linear.New(2, linear.Options{}), activation.New(activation.Identity), linear.New(1, linear.Options{NoBias: true})))
	defer func() { check(t, m.Close()) }()
	layout := m.Parameters().Layout()
	if len(layout) != 3 || layout[0].Name != "layer.0.weight" || layout[1].Offset != 4 || layout[2].Offset != 6 || m.Parameters().Len() != 8 {
		t.Fatal(layout)
	}
	check(t, m.Parameters().Load(ctx, []float64{1, 2, 3, 4, 0, 1, 5, 6}))
	x := mat(2, 2, []float64{1, 2, -1, 0})
	near(t, must(m.Predict(ctx, x)).Data(), []float64{101, -11}, 1e-12)
	saved := must(m.Parameters().Values(ctx))
	saved[0] = 100
	near(t, must(m.Parameters().Values(ctx)), []float64{1, 2, 3, 4, 0, 1, 5, 6}, 0)
	bad := slices.Clone(saved)
	bad[0] = math.NaN()
	wantErr(t, m.Parameters().Load(ctx, bad), learning.ErrNonFinite)
	_, err := m.Predict(ctx, mat(1, 1, []float64{0}))
	wantErr(t, err, learning.ErrDimension)
	_, err = parameter.New(ctx, e, []parameter.Spec{{Name: "w", Rows: 1, Cols: 1}, {Name: "w", Rows: 1, Cols: 1}}, 1)
	wantErr(t, err, learning.ErrInvalidOption)
	a := must(model.NewMLP(ctx, e, model.MLPOptions{Widths: []int{2, 4, 1}, Hidden: activation.ReLU, Seed: 7}))
	defer func() { check(t, a.Close()) }()
	b := must(model.NewMLP(ctx, e, model.MLPOptions{Widths: []int{2, 4, 1}, Hidden: activation.ReLU, Seed: 7}))
	defer func() { check(t, b.Close()) }()
	near(t, must(a.Parameters().Values(ctx)), must(b.Parameters().Values(ctx)), 0)
}

func checkLoss(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	for _, tc := range []struct {
		k    loss.Kind
		y, z dense.Matrix[float64]
		grad []float64
	}{
		{loss.SquaredError, mat(1, 2, []float64{1, 0}), mat(1, 2, []float64{2, -3}), []float64{1, -3}},
		{loss.AbsoluteError, mat(1, 2, []float64{1, 0}), mat(1, 2, []float64{2, -3}), []float64{.5, -.5}},
		{loss.BinaryLogits, mat(1, 4, []float64{1, 0, 1, 0}), mat(1, 4, []float64{0, 0, 1000, -1000}), []float64{-.125, .125, 0, 0}},
		{loss.CategoricalLogits, mat(2, 3, []float64{1, 0, 0, 0, 1, 0}), mat(2, 3, []float64{1000, 1000, 1000, -1000, 0, 1000}), []float64{-1.0 / 3, 1.0 / 6, 1.0 / 6, 0, -.5, .5}},
	} {
		func() {
			g := must(ad.New(ctx, e))
			defer func() { check(t, g.Close()) }()
			y := must(g.Input(ctx, tc.y.Rows(), tc.y.Cols(), tc.y.Data(), false))
			z := must(g.Input(ctx, tc.z.Rows(), tc.z.Cols(), tc.z.Data(), true))
			v := must(tc.k.Tensor(ctx, g, y, z))
			check(t, g.Backward(ctx, v))
			near(t, must(g.Values(ctx, v)), []float64{must(tc.k.Evaluate(tc.y, tc.z))}, 1e-10)
			near(t, must(g.Gradients(ctx, z)), tc.grad, 1e-10)
		}()
	}
	g := must(ad.New(ctx, e))
	defer func() { check(t, g.Close()) }()
	z := must(g.Input(ctx, 2, 3, []float64{1e300, 1e300, 1e300, 1, 2, 3}, true))
	s := must(g.SoftmaxRows(ctx, z))
	p := must(g.Values(ctx, s))
	near(t, p[:3], []float64{1.0 / 3, 1.0 / 3, 1.0 / 3}, 1e-10)
	near(t, []float64{p[3] + p[4] + p[5]}, []float64{1}, 1e-10)
	check(t, g.Backward(ctx, must(g.Sum(ctx, s))))
	near(t, must(g.Gradients(ctx, z)), make([]float64, 6), 1e-10)
	wantErr(t, loss.BinaryLogits.ValidateTargets(mat(1, 1, []float64{.5})), learning.ErrInvalidLabel)
	wantErr(t, loss.CategoricalLogits.ValidateTargets(mat(1, 2, []float64{.3, .3})), learning.ErrInvalidLabel)
}

func checkRegression(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := mat(7, 1, []float64{-3, -2, -1, 0, 1, 2, 3})
	y := mat(7, 1, []float64{-5, -3, -1, 1, 3, 5, 7})
	d := must(training.NewDataset(ctx, e, x, y, loss.SquaredError))
	defer func() { check(t, d.Close()) }()
	opts := model.MLPOptions{Widths: []int{1, 1}, Seed: 42}
	config := stochastic.Config{Kind: stochastic.Adam, LearningRate: .06}
	m := must(model.NewMLP(ctx, e, opts))
	defer func() { check(t, m.Close()) }()
	tr := must(training.New(ctx, m, config))
	defer func() { check(t, tr.Close()) }()
	initial := must(tr.Evaluate(ctx, d, 3))
	history := must(tr.Fit(ctx, d, training.FitOptions{Epochs: 100, BatchSize: 3, Shuffle: true, Seed: 7, Validation: d}))
	if len(history.Epochs) != 100 || tr.Steps() != 300 || history.Epochs[99].Steps != 300 {
		t.Fatal(len(history.Epochs), tr.Steps())
	}
	final := must(tr.Evaluate(ctx, d, 2))
	if final > 1e-5 || final >= initial {
		t.Fatal(initial, final)
	}
	near(t, must(m.Predict(ctx, x)).Data(), y.Data(), .003)
	// Checkpoint exact continuation with model and optimizer history.
	var buf bytes.Buffer
	check(t, checkpoint.Save(ctx, &buf, m, tr))
	opts.Seed = 99
	m2 := must(model.NewMLP(ctx, e, opts))
	defer func() { check(t, m2.Close()) }()
	tr2 := must(training.New(ctx, m2, config))
	defer func() { check(t, tr2.Close()) }()
	check(t, checkpoint.Load(ctx, bytes.NewReader(buf.Bytes()), m2, tr2))
	if tr2.Steps() != tr.Steps() {
		t.Fatal(tr2.Steps(), tr.Steps())
	}
	near(t, must(m2.Parameters().Values(ctx)), must(m.Parameters().Values(ctx)), 0)
	check(t, func() error { _, err := tr.Step(ctx, d); return err }())
	check(t, func() error { _, err := tr2.Step(ctx, d); return err }())
	near(t, must(m2.Parameters().Values(ctx)), must(m.Parameters().Values(ctx)), 1e-12)
	snap := must(checkpoint.Capture(ctx, m, tr))
	original := must(m2.Parameters().Values(ctx))
	snap.Version = 99
	wantErr(t, snap.Apply(ctx, m2, tr2), checkpoint.ErrVersion)
	near(t, must(m2.Parameters().Values(ctx)), original, 0)
	snap.Version = checkpoint.Version
	snap.Optimizer.State.SecondMoment[0] = -1
	wantErr(t, snap.Apply(ctx, m2, tr2), stochastic.ErrOption)
	near(t, must(m2.Parameters().Values(ctx)), original, 0)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err := tr2.Fit(canceled, d, training.FitOptions{})
	wantErr(t, err, context.Canceled)
	t.Logf("regression MSE %.6g -> %.6g", initial, final)
}

func checkXOR(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := mat(4, 2, []float64{0, 0, 0, 1, 1, 0, 1, 1})
	y := mat(4, 1, []float64{0, 1, 1, 0})
	m := must(model.NewMLP(ctx, e, model.MLPOptions{Widths: []int{2, 8, 1}, Hidden: activation.Tanh, Seed: 9}))
	defer func() { check(t, m.Close()) }()
	d := must(training.NewDataset(ctx, e, x, y, loss.BinaryLogits))
	defer func() { check(t, d.Close()) }()
	tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .05}))
	defer func() { check(t, tr.Close()) }()
	initial := must(tr.Evaluate(ctx, d, 0))
	h := must(tr.Fit(ctx, d, training.FitOptions{Epochs: 250, StopLoss: .025}))
	final := must(tr.Evaluate(ctx, d, 0))
	out := must(m.Predict(ctx, x))
	for i, v := range out.Data() {
		if (v >= 0) != (y.Data()[i] == 1) {
			t.Fatal(out.Data())
		}
	}
	if final > .04 || !h.StoppedEarly {
		t.Fatal(initial, final, len(h.Epochs))
	}
	classes := must(m.PredictClasses(ctx, x, loss.BinaryLogits))
	if !slices.Equal(classes, []int{0, 1, 1, 0}) {
		t.Fatal(classes)
	}
	probs := must(m.PredictProba(ctx, x, loss.BinaryLogits))
	for i, v := range probs.Data() {
		if (v >= .5) != (y.Data()[i] == 1) {
			t.Fatal(probs.Data())
		}
	}
	t.Logf("XOR BCE %.6g -> %.6g, %d epochs", initial, final, len(h.Epochs))
}

func checkMulticlass(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	x := mat(6, 2, []float64{-2, -2, -3, -2, 2, -2, 3, -2, 0, 2, 0, 3})
	y := mat(6, 3, []float64{1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1})
	m := must(model.NewMLP(ctx, e, model.MLPOptions{Widths: []int{2, 3}, Seed: 12}))
	defer func() { check(t, m.Close()) }()
	d := must(training.NewDataset(ctx, e, x, y, loss.CategoricalLogits))
	defer func() { check(t, d.Close()) }()
	tr := must(training.New(ctx, m, stochastic.Config{Kind: stochastic.Adam, LearningRate: .05}))
	defer func() { check(t, tr.Close()) }()
	initial := must(tr.Evaluate(ctx, d, 0))
	must(tr.Fit(ctx, d, training.FitOptions{Epochs: 100, BatchSize: 4, Shuffle: true, Seed: 1}))
	final := must(tr.Evaluate(ctx, d, 0))
	pred := must(m.Predict(ctx, x))
	for i := 0; i < x.Rows(); i++ {
		best := 0
		for j, v := range pred.Row(i) {
			if v > pred.At(i, best) {
				best = j
			}
		}
		if y.At(i, best) != 1 {
			t.Fatal(pred.Data())
		}
	}
	if final > .05 {
		t.Fatal(initial, final)
	}
	classes := must(m.PredictClasses(ctx, x, loss.CategoricalLogits))
	if !slices.Equal(classes, []int{0, 0, 1, 1, 2, 2}) {
		t.Fatal(classes)
	}
	probs := must(m.PredictProba(ctx, x, loss.CategoricalLogits))
	for i := 0; i < probs.Rows(); i++ {
		var sum float64
		for _, p := range probs.Row(i) {
			sum += p
		}
		near(t, []float64{sum}, []float64{1}, 1e-10)
	}
	t.Logf("multiclass CE %.6g -> %.6g", initial, final)
}
