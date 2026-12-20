package autodiff_test

import (
	"context"
	"errors"
	"math"
	"os"
	"testing"

	"go-toolkit/algo/internal/resident"
	"go-toolkit/algo/numeric/differentiation/autodiff"
	"go-toolkit/algo/numeric/differentiation/autodiff/forward"
	"go-toolkit/algo/numeric/differentiation/autodiff/reverse"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/algo/numeric/differentiation/autodiff/rule"
	"go-toolkit/algo/numeric/differentiation/autodiff/tape"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/algo/optimization/stochastic/adam"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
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
		t.Fatalf("error %v, want %v", err, want)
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
		dev := must(rt.Open(ctx, d.ID))
		return must(rt.Execution(dev))
	}
	if gpu && os.Getenv("CUDA_REQUIRE_NUMERICAL_PTX") != "1" {
		t.Skip("CUDA numerical PTX unavailable")
	}
	t.Fatal("no eligible device")
	return nil
}

func TestForward(t *testing.T) {
	ctx := context.Background()
	f := func(_ context.Context, x []forward.Dual) ([]forward.Dual, error) {
		return []forward.Dual{forward.Add(forward.Mul(x[0], x[1]), forward.Sin(x[0])), forward.Div(forward.Exp(x[1]), forward.Add(x[0], forward.Constant(3)))}, nil
	}
	x := []float64{1.2, -.4}
	d := []float64{.7, -.3}
	v, j, err := forward.Jacobian(ctx, f, x)
	check(t, err)
	q := math.Exp(x[1]) / (x[0] + 3)
	expected := []float64{x[1] + math.Cos(x[0]), x[0], -q / (x[0] + 3), q}
	near(t, v, []float64{x[0]*x[1] + math.Sin(x[0]), q}, 1e-12)
	near(t, j.Data(), expected, 1e-12)
	_, jvp, err := forward.JVP(ctx, f, x, d)
	check(t, err)
	near(t, jvp, []float64{expected[0]*d[0] + expected[1]*d[1], expected[2]*d[0] + expected[3]*d[1]}, 1e-12)
	for op := rule.Neg; op <= rule.Pow; op++ {
		p := 2.7
		x := 1.3
		h := 1e-6
		if op == rule.Abs || op == rule.ReLU {
			x = -1.3
		}
		dual := forward.Unary(op, forward.Variable(x, 1), p)
		a, _ := rule.EvalUnary(op, x+h, p)
		b, _ := rule.EvalUnary(op, x-h, p)
		near(t, []float64{dual.Tangent}, []float64{(a - b) / (2 * h)}, 1e-8)
	}
	near(t, []float64{forward.ReLU(forward.Variable(0, 1)).Tangent, forward.Abs(forward.Variable(0, 1)).Tangent, forward.Pow(forward.Variable(0, 1), 0).Tangent}, []float64{0, 0, 0}, 0)
	_, _, err = forward.JVP(ctx, f, x, nil)
	wantErr(t, err, autodiff.ErrDimension)
}

func TestScalarReverse(t *testing.T) {
	ctx := context.Background()
	var a reverse.Tape
	x := must(a.Variable(2))
	y := must(a.Variable(3))
	unused := must(a.Variable(1))
	constant := must(a.Constant(4))
	shared := must(a.Mul(x, y))
	result := must(a.Add(must(a.Mul(shared, shared)), x))
	near(t, []float64{result.Primal()}, []float64{38}, 0)
	near(t, must(a.Grad(ctx, result, x, y, shared, unused, constant)), []float64{37, 24, 12, 0, 0}, 0)
	near(t, must(a.VJP(ctx, []reverse.Value{result, shared, result}, []float64{2, 3, -1}, x, y)), []float64{46, 30}, 0)
	near(t, must(a.Grad(ctx, constant, x, constant)), []float64{0, 0}, 0)
	var b reverse.Tape
	_, err := b.Add(x, must(b.Variable(1)))
	wantErr(t, err, autodiff.ErrForeignValue)
	_, err = a.Sqrt(must(a.Variable(0)))
	wantErr(t, err, autodiff.ErrNonFinite)
	a.Reset()
	_, err = a.Grad(ctx, result, x)
	wantErr(t, err, autodiff.ErrForeignValue)
	var graph tape.Tape[int]
	p := must(graph.Record(1))
	q := must(graph.Record(2, p, p))
	r := must(graph.Record(3, q))
	order := must(graph.Reverse(r))
	if len(order) != 3 || order[0] != r || order[1] != q || order[2] != p {
		t.Fatal(order)
	}
	parents := must(graph.Parents(q))
	if len(parents) != 2 || parents[0] != p || parents[1] != p {
		t.Fatal(parents)
	}
	graph.Reset()
	if graph.Valid(p) {
		t.Fatal("expired ID")
	}
}

func TestPhase3Backends(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			e := execution(t, gpu)
			t.Run("Matrix", func(t *testing.T) { checkMatrix(t, e) })
			t.Run("Rules", func(t *testing.T) { checkRules(t, e) })
			t.Run("Optimizers", func(t *testing.T) { checkOptimizers(t, e) })
			t.Run("Training", func(t *testing.T) { checkTraining(t, e) })
		})
	}
}

func checkMatrix(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	g := must(ad.New(ctx, e))
	defer func() { check(t, g.Close()) }()
	x := must(g.Input(ctx, 2, 3, []float64{1, 2, 3, -1, 0, 2}, true))
	w := must(g.Input(ctx, 3, 2, []float64{1, 2, 3, 4, 5, 6}, true))
	b := must(g.Input(ctx, 1, 2, []float64{.5, -1}, true))
	z := must(g.AddBias(ctx, must(g.MatMul(ctx, x, w)), b))
	y := []float64{22.5, 27, 9.5, 9}
	near(t, must(g.Values(ctx, z)), y, 1e-11)
	loss := must(g.Mean(ctx, must(g.Square(ctx, z))))
	expectedLoss := 0.0
	for _, v := range y {
		expectedLoss += v * v / 4
	}
	near(t, must(g.Values(ctx, loss)), []float64{expectedLoss}, 1e-11)
	check(t, g.Backward(ctx, loss))
	// Independently compute affine-MSE derivatives.
	xx := []float64{1, 2, 3, -1, 0, 2}
	ww := []float64{1, 2, 3, 4, 5, 6}
	gx, gw, gb := make([]float64, 6), make([]float64, 6), make([]float64, 2)
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			d := y[2*i+j] / 2
			gb[j] += d
			for k := 0; k < 3; k++ {
				gx[3*i+k] += d * ww[2*k+j]
				gw[2*k+j] += d * xx[3*i+k]
			}
		}
	}
	near(t, must(g.Gradients(ctx, x)), gx, 1e-10)
	near(t, must(g.Gradients(ctx, w)), gw, 1e-10)
	near(t, must(g.Gradients(ctx, b)), gb, 1e-10)
	check(t, g.Backward(ctx, loss))
	near(t, must(g.Gradients(ctx, w)), gw, 1e-10)
	// Repeated same operand, transpose, row reductions and disconnected branch.
	doubled := must(g.Add(ctx, w, w))
	trans := must(g.Transpose(ctx, doubled))
	reduced := must(g.SumRows(ctx, trans))
	check(t, g.Backward(ctx, must(g.Sum(ctx, reduced))))
	near(t, must(g.Gradients(ctx, w)), []float64{2, 2, 2, 2, 2, 2}, 1e-11)
	_, err := g.Gradient(x)
	wantErr(t, err, autodiff.ErrNoGradient)
	w2 := must(g.Square(ctx, w))
	space := must(resident.New(ctx, e))
	defer func() { check(t, space.Close()) }()
	seed := must(resident.Upload(ctx, space, []float64{1, -2, 3, -4, 5, -6}))
	check(t, g.VJP(ctx, w2, seed))
	near(t, must(g.Gradients(ctx, w)), []float64{2, -8, 18, -32, 50, -72}, 1e-11)
	// Reuse a previous gradient as the next seed (must snapshot before clearing).
	old := must(g.Gradient(w))
	check(t, g.VJP(ctx, w2, old))
	near(t, must(g.Gradients(ctx, w)), []float64{4, -32, 108, -256, 500, -864}, 1e-10)
	_, err = g.Add(ctx, w, b)
	wantErr(t, err, autodiff.ErrDimension)
	foreign := must(ad.New(ctx, e))
	defer func() { check(t, foreign.Close()) }()
	_, err = g.Add(ctx, w, must(foreign.Input(ctx, 3, 2, ww, true)))
	wantErr(t, err, autodiff.ErrForeignValue)
}

func checkRules(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	g := must(ad.New(ctx, e))
	defer func() { check(t, g.Close()) }()
	for op := rule.Neg; op <= rule.Pow; op++ {
		vals := []float64{.5, 1.3, 2}
		if op == rule.ReLU || op == rule.Abs {
			vals = []float64{-1, 0, 2}
		}
		x := must(g.Input(ctx, 1, len(vals), vals, true))
		y := must(g.Unary(ctx, op, x, 2.7))
		check(t, g.Backward(ctx, must(g.Sum(ctx, y))))
		expected, derivative := make([]float64, len(vals)), make([]float64, len(vals))
		for i, v := range vals {
			expected[i], derivative[i] = rule.EvalUnary(op, v, 2.7)
		}
		near(t, must(g.Values(ctx, y)), expected, 1e-10)
		near(t, must(g.Gradients(ctx, x)), derivative, 1e-10)
	}
	x := must(g.Input(ctx, 1, 2, []float64{2, 3}, true))
	y := must(g.Input(ctx, 1, 2, []float64{4, 5}, true))
	z := must(g.Div(ctx, must(g.Mul(ctx, x, x)), y))
	loss := must(g.Sum(ctx, must(g.Scale(ctx, must(g.Sub(ctx, z, x)), 2))))
	check(t, g.Backward(ctx, loss))
	near(t, must(g.Gradients(ctx, x)), []float64{0, .4}, 1e-10)
	near(t, must(g.Gradients(ctx, y)), []float64{-.5, -.72}, 1e-10)
	bad := must(g.Input(ctx, 1, 1, []float64{0}, true))
	err := g.Backward(ctx, must(g.Unary(ctx, rule.Sqrt, bad, 0)))
	wantErr(t, err, autodiff.ErrNonFinite)
	_, err = g.Gradient(bad)
	wantErr(t, err, autodiff.ErrNoGradient)
}

func configs() []stochastic.Config {
	return []stochastic.Config{
		{Kind: stochastic.SGD, LearningRate: .07, WeightDecay: .02},
		{Kind: stochastic.Momentum, LearningRate: .07, Beta1: .8},
		{Kind: stochastic.Momentum, LearningRate: .07, Beta1: .8, Nesterov: true},
		{Kind: stochastic.AdaGrad, LearningRate: .07, Epsilon: 1e-6},
		{Kind: stochastic.RMSProp, LearningRate: .07, Beta2: .8, Epsilon: 1e-6},
		{Kind: stochastic.Adam, LearningRate: .07, Beta1: .8, Beta2: .9, Epsilon: 1e-6, WeightDecay: .02},
	}
}
func reference(c stochastic.Config, step int, p, g, m, v []float64) {
	for i, grad := range g {
		var delta float64
		switch c.Kind {
		case stochastic.SGD:
			delta = grad
		case stochastic.Momentum:
			m[i] = c.Beta1*m[i] + grad
			delta = m[i]
			if c.Nesterov {
				delta = grad + c.Beta1*m[i]
			}
		case stochastic.AdaGrad:
			v[i] += grad * grad
			delta = grad / (math.Sqrt(v[i]) + c.Epsilon)
		case stochastic.RMSProp:
			v[i] = c.Beta2*v[i] + (1-c.Beta2)*grad*grad
			delta = grad / (math.Sqrt(v[i]) + c.Epsilon)
		case stochastic.Adam:
			m[i] = c.Beta1*m[i] + (1-c.Beta1)*grad
			v[i] = c.Beta2*v[i] + (1-c.Beta2)*grad*grad
			delta = (m[i] / (1 - math.Pow(c.Beta1, float64(step)))) / (math.Sqrt(v[i]/(1-math.Pow(c.Beta2, float64(step)))) + c.Epsilon)
		}
		p[i] = (1-c.LearningRate*c.WeightDecay)*p[i] - c.LearningRate*delta
	}
}

func TestNativeOptimizers(t *testing.T) {
	ctx := context.Background()
	for _, c := range configs() {
		o := must(stochastic.New(3, c))
		p, want, m, v := []float64{1, 2, -3}, []float64{1, 2, -3}, make([]float64, 3), make([]float64, 3)
		for step := 1; step <= 5; step++ {
			g := []float64{float64(step) / 4, -.7, 0}
			reference(c, step, want, g, m, v)
			check(t, o.Step(ctx, p, g))
			near(t, p, want, 1e-12)
		}
		s := o.State()
		if s.Steps != 5 {
			t.Fatal(s)
		}
		if len(s.FirstMoment) > 0 {
			near(t, s.FirstMoment, m, 1e-12)
		}
		if len(s.SecondMoment) > 0 {
			near(t, s.SecondMoment, v, 1e-12)
		}
		wantErr(t, o.Step(ctx, p, []float64{0, math.NaN(), 0}), stochastic.ErrNonFinite)
		near(t, p, want, 0)
		if o.Steps() != 5 {
			t.Fatal(o.Steps())
		}
		o.Reset()
		if o.Steps() != 0 {
			t.Fatal(o.Steps())
		}
	}
	o := must(adam.New(1, adam.Options{LearningRate: .01}))
	p := []float64{1}
	for i := 0; i < 700; i++ {
		check(t, o.Step(ctx, p, []float64{2 * p[0]}))
	}
	near(t, p, []float64{0}, 1e-5)
	o = must(adam.New(1, adam.Options{}))
	p = []float64{1}
	wantErr(t, o.Step(ctx, p, []float64{math.MaxFloat64}), stochastic.ErrNonFinite)
	near(t, p, []float64{1}, 0)
	if o.Steps() != 0 {
		t.Fatal(o.Steps())
	}
}

func checkOptimizers(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	space := must(resident.New(ctx, e))
	defer func() { check(t, space.Close()) }()
	for _, c := range configs() {
		o := must(stochastic.NewResident(ctx, e, 3, c))
		p := must(resident.Upload(ctx, space, []float64{1, 2, -3}))
		g := must(resident.Alloc[float64](ctx, space, 3))
		want, m, v := []float64{1, 2, -3}, make([]float64, 3), make([]float64, 3)
		for step := 1; step <= 5; step++ {
			grad := []float64{float64(step) / 4, -.7, 0}
			check(t, resident.Write(ctx, space, g, grad))
			reference(c, step, want, grad, m, v)
			check(t, o.Step(ctx, p, g))
			near(t, must(resident.Download(ctx, space, p)), want, 1e-11)
			near(t, must(resident.Download(ctx, space, g)), grad, 0)
		}
		state := must(o.State(ctx))
		if state.Steps != 5 {
			t.Fatal(state)
		}
		if len(state.FirstMoment) > 0 {
			near(t, state.FirstMoment, m, 1e-11)
		}
		if len(state.SecondMoment) > 0 {
			near(t, state.SecondMoment, v, 1e-11)
		}
		check(t, resident.Write(ctx, space, g, []float64{0, math.NaN(), 0}))
		wantErr(t, o.Step(ctx, p, g), stochastic.ErrNonFinite)
		if o.Steps() != 5 {
			t.Fatal(o.Steps())
		}
		near(t, must(resident.Download(ctx, space, p)), want, 1e-11)
		check(t, o.Reset(ctx))
		if o.Steps() != 0 {
			t.Fatal(o.Steps())
		}
		check(t, o.Close())
	}
}

func checkTraining(t *testing.T, e *compute.Execution) {
	ctx := context.Background()
	space := must(resident.New(ctx, e))
	defer func() { check(t, space.Close()) }()
	x := must(resident.Upload(ctx, space, []float64{-1, 0, 1}))
	y := must(resident.Upload(ctx, space, []float64{-1, 1, 3}))
	p := must(resident.Upload(ctx, space, []float64{0, 0}))
	w := must(p.Slice(0, 1))
	b := must(p.Slice(1, 2))
	optW := must(stochastic.NewResident(ctx, e, 1, stochastic.Config{Kind: stochastic.SGD, LearningRate: .2}))
	defer func() { check(t, optW.Close()) }()
	optB := must(stochastic.NewResident(ctx, e, 1, stochastic.Config{Kind: stochastic.SGD, LearningRate: .2}))
	defer func() { check(t, optB.Close()) }()
	for i := 0; i < 40; i++ {
		func() {
			g := must(ad.New(ctx, e))
			defer func() { check(t, g.Close()) }()
			tx := must(g.Borrow(ctx, 3, 1, x, false))
			ty := must(g.Borrow(ctx, 3, 1, y, false))
			tw := must(g.Borrow(ctx, 1, 1, w, true))
			tb := must(g.Borrow(ctx, 1, 1, b, true))
			pred := must(g.AddBias(ctx, must(g.MatMul(ctx, tx, tw)), tb))
			loss := must(g.Mean(ctx, must(g.Square(ctx, must(g.Sub(ctx, pred, ty))))))
			check(t, g.Backward(ctx, loss))
			// Backward has drained the tape. No further tape evaluation follows
			// these in-place parameter updates.
			check(t, optW.Step(ctx, w, must(g.Gradient(tw))))
			check(t, optB.Step(ctx, b, must(g.Gradient(tb))))
		}()
	}
	near(t, must(resident.Download(ctx, space, p)), []float64{2, 1}, 2e-5)
}
