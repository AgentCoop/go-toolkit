package learning_test

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"slices"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/density"
	"go-toolkit/algo/learning/ensemble"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/algo/learning/svm"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
)

func wantLabels(t *testing.T, got, want []int) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("labels %v, want %v", got, want)
	}
}
func wantError(t *testing.T, got, want error) {
	t.Helper()
	if !errors.Is(got, want) {
		t.Fatalf("error %v, want %v", got, want)
	}
}
func probabilities(t *testing.T, p dense.Matrix[float64]) {
	t.Helper()
	for i := 0; i < p.Rows(); i++ {
		var sum float64
		for _, v := range p.Row(i) {
			if !(v >= 0 && v <= 1+1e-12) {
				t.Fatalf("invalid probability %g", v)
			}
			sum += v
		}
		near(t, []float64{sum}, []float64{1}, 1e-12)
	}
}

func TestPhase2Neighbors(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{0, 0, 0, 0, 2, 0, 0, 3})
	q := matrix(t, 2, 2, []float64{0, 0, 1, 0})
	idx, err := neighbors.FitIndex(ctx, x, neighbors.Euclidean)
	check(t, err)
	n, err := idx.KNeighbors(q, 3)
	check(t, err)
	if n[0][0].Index != 0 || n[0][1].Index != 1 || n[0][2].Index != 2 || n[1][0].Index != 0 || n[1][1].Index != 1 || n[1][2].Index != 2 {
		t.Fatal(n)
	}
	near(t, []float64{n[0][2].Distance, n[1][2].Distance}, []float64{2, 1}, 1e-12)
	r, err := idx.RadiusNeighbors(q, 0)
	check(t, err)
	if len(r[0]) != 2 || len(r[1]) != 0 {
		t.Fatal(r)
	}
	man, err := neighbors.FitIndex(ctx, x, neighbors.Manhattan)
	check(t, err)
	n, err = man.KNeighbors(matrix(t, 1, 2, []float64{1, 1}), 4)
	check(t, err)
	near(t, []float64{n[0][0].Distance, n[0][3].Distance}, []float64{2, 3}, 1e-12)
	c, err := neighbors.FitClassifier(ctx, x, []int{8, -3, 8, 2}, neighbors.Options{K: 3, Weight: neighbors.InverseDistance})
	check(t, err)
	wantLabels(t, c.Classes(), []int{-3, 2, 8})
	p, err := c.PredictProba(q)
	check(t, err)
	near(t, p.Data(), []float64{.5, 0, .5, 1.0 / 3, 0, 2.0 / 3}, 1e-12)
	labels, err := c.Predict(q)
	check(t, err)
	wantLabels(t, labels, []int{-3, 8})
	y := []float64{2, 6, 40, 100}
	reg, err := neighbors.FitRegressor(ctx, x, y, neighbors.Options{K: 3, Weight: neighbors.InverseDistance})
	check(t, err)
	x.Set(0, 0, 500)
	y[0] = 1000
	z, err := reg.Predict(q)
	check(t, err)
	near(t, z, []float64{4, 16}, 1e-12)
	// Exact top-k matches a full, independently sorted brute-force search.
	rnd := rand.New(rand.NewSource(11))
	many := make([]float64, 60)
	for i := range many {
		many[i] = rnd.Float64() * 8
	}
	data := matrix(t, 20, 3, many)
	index, err := neighbors.FitIndex(ctx, data, neighbors.Euclidean)
	check(t, err)
	all, err := index.RadiusNeighbors(data, 100)
	check(t, err)
	top, err := index.KNeighbors(data, 7)
	check(t, err)
	for i := range top {
		if !slices.Equal(top[i], all[i][:7]) {
			t.Fatal(top[i], all[i])
		}
	}
}

func TestPhase2Bayes(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{3, 0, 2, 0, 0, 2, 0, 3})
	labels := []int{9, 9, -2, -2}
	multi, err := bayes.FitMultinomial(ctx, x, labels, bayes.CountOptions{})
	check(t, err)
	q := matrix(t, 3, 2, []float64{1, 0, 0, 1, 0, 0})
	p, err := multi.PredictProba(q)
	check(t, err)
	near(t, p.Data(), []float64{1.0 / 7, 6.0 / 7, 6.0 / 7, 1.0 / 7, .5, .5}, 1e-12)
	got, err := multi.Predict(q)
	check(t, err)
	wantLabels(t, got, []int{9, -2, -2})
	b, err := bayes.FitBernoulli(ctx, matrix(t, 4, 2, []float64{1, 0, 1, 0, 0, 1, 0, 1}), labels, bayes.CountOptions{})
	check(t, err)
	p, err = b.PredictProba(q)
	check(t, err)
	near(t, p.Data(), []float64{.1, .9, .9, .1, .5, .5}, 1e-12)
	g, err := bayes.FitGaussian(ctx, matrix(t, 4, 1, []float64{-2, 0, 2, 4}), []int{0, 0, 1, 1}, bayes.GaussianOptions{})
	check(t, err)
	p, err = g.PredictProba(matrix(t, 3, 1, []float64{-1, 1, 3}))
	check(t, err)
	p0 := 1 / (1 + math.Exp(-8))
	near(t, p.Data(), []float64{p0, 1 - p0, .5, .5, 1 - p0, p0}, 1e-12)
	constant, err := bayes.FitGaussian(ctx, matrix(t, 2, 1, []float64{-1, 1}), []int{0, 1}, bayes.GaussianOptions{})
	check(t, err)
	p, err = constant.PredictProba(matrix(t, 2, 1, []float64{-1, 1}))
	check(t, err)
	near(t, p.Data(), []float64{1, 0, 0, 1}, 1e-12)
	// high-dimensional inputs would underflow if likelihoods were multiplied.
	wide := make([]float64, 6000)
	for i := 0; i < 3000; i++ {
		wide[i] = 1
		wide[3000+i] = 2
	}
	w := matrix(t, 2, 3000, wide)
	high, err := bayes.FitMultinomial(ctx, w, []int{1, 2}, bayes.CountOptions{})
	check(t, err)
	p, err = high.PredictProba(w)
	check(t, err)
	probabilities(t, p)
}

func TestPhase2Tree(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 1, []float64{0, 1, 2, 3, 4, 5})
	labels := []int{-2, -2, -2, 7, 7, 7}
	c, err := tree.FitClassifier(ctx, x, labels, tree.Options{MaxDepth: 1})
	check(t, err)
	if c.Depth() != 1 || c.NodeCount() != 3 {
		t.Fatal(c.Depth(), c.NodeCount())
	}
	got, err := c.Predict(x)
	check(t, err)
	wantLabels(t, got, labels)
	reg, err := tree.FitRegressor(ctx, x, []float64{1, 2, 3, 8, 9, 10}, tree.Options{MaxDepth: 1})
	check(t, err)
	z, err := reg.Predict(x)
	check(t, err)
	near(t, z, []float64{2, 2, 2, 9, 9, 9}, 1e-12)
	// Duplicate feature values cannot be separated by a CART threshold.
	dup := matrix(t, 4, 1, []float64{1, 1, 1, 1})
	c, err = tree.FitClassifier(ctx, dup, []int{1, 2, 1, 3}, tree.Options{})
	check(t, err)
	if c.NodeCount() != 1 {
		t.Fatal(c.NodeCount())
	}
	p, err := c.PredictProba(dup)
	check(t, err)
	near(t, p.Row(0), []float64{.5, .25, .25}, 1e-12)
	c, err = tree.FitClassifier(ctx, x, labels, tree.Options{MinSamplesLeaf: 4})
	check(t, err)
	if c.NodeCount() != 1 {
		t.Fatal(c.NodeCount())
	}
	a := 1.0
	b := math.Nextafter(a, 2)
	adj := matrix(t, 2, 1, []float64{a, b})
	c, err = tree.FitClassifier(ctx, adj, []int{0, 1}, tree.Options{})
	check(t, err)
	got, err = c.Predict(adj)
	check(t, err)
	wantLabels(t, got, []int{0, 1})
	// Compare every possible root threshold to the chosen stump's SSE.
	rnd := rand.New(rand.NewSource(17))
	for trial := 0; trial < 20; trial++ {
		y := make([]float64, 6)
		for i := range y {
			y[i] = rnd.Float64() * 10
		}
		m, err := tree.FitRegressor(ctx, x, y, tree.Options{MaxDepth: 1})
		check(t, err)
		pred, err := m.Predict(x)
		check(t, err)
		sse := 0.0
		for i, v := range pred {
			sse += (v - y[i]) * (v - y[i])
		}
		best := math.Inf(1)
		for cut := 1; cut < len(y); cut++ {
			var l, r float64
			for i, v := range y {
				if i < cut {
					l += v / float64(cut)
				} else {
					r += v / float64(len(y)-cut)
				}
			}
			loss := 0.0
			for i, v := range y {
				z := r
				if i < cut {
					z = l
				}
				loss += (v - z) * (v - z)
			}
			best = min(best, loss)
		}
		near(t, []float64{sse}, []float64{best}, 1e-12)
	}
	// Compare root Gini criterion against exhaustive thresholds.
	for trial := 0; trial < 50; trial++ {
		y := make([]int, 6)
		for i := range y {
			y[i] = rnd.Intn(3)
		}
		m, err := tree.FitClassifier(ctx, x, y, tree.Options{MaxDepth: 1})
		check(t, err)
		p, err := m.PredictProba(x)
		check(t, err)
		loss := 0.0
		for i := range y {
			for _, v := range p.Row(i) {
				loss += v * (1 - v)
			}
		}
		best := math.Inf(1)
		for cut := 1; cut < len(y); cut++ {
			var counts [2][3]int
			for i, c := range y {
				g := 0
				if i >= cut {
					g = 1
				}
				counts[g][c]++
			}
			score := 0.0
			for g, n := range []int{cut, len(y) - cut} {
				for _, c := range counts[g] {
					score += float64(c) * (1 - float64(c)/float64(n))
				}
			}
			best = min(best, score)
		}
		near(t, []float64{loss}, []float64{best}, 1e-12)
	}
}

func TestPhase2Ensemble(t *testing.T) {
	ctx := context.Background()
	values := make([]float64, 60)
	labels := make([]int, 60)
	y := make([]float64, 60)
	for i := range values {
		values[i] = float64(i)
		labels[i] = i / 20
		y[i] = float64(labels[i]) * 10
	}
	x := matrix(t, 60, 1, values)
	o := ensemble.ForestOptions{Trees: 32, Seed: 7, Workers: 1, Tree: tree.Options{MaxFeatures: 1}}
	a, err := ensemble.FitForestClassifier(ctx, x, labels, o)
	check(t, err)
	o.Workers = 4
	b, err := ensemble.FitForestClassifier(ctx, x, labels, o)
	check(t, err)
	p, err := a.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	q, err := b.PredictProba(x)
	check(t, err)
	if !slices.Equal(p.Data(), q.Data()) {
		t.Fatal("worker-dependent model")
	}
	got, err := b.Predict(matrix(t, 3, 1, []float64{5, 30, 55}))
	check(t, err)
	wantLabels(t, got, []int{0, 1, 2})
	// A one-row bootstrap omits classes, but probability columns must align.
	o.SampleSize = 1
	small, err := ensemble.FitForestClassifier(ctx, x, labels, o)
	check(t, err)
	p, err = small.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	if p.Cols() != 3 {
		t.Fatal(p.Cols())
	}
	o.SampleSize = 0
	r, err := ensemble.FitForestRegressor(ctx, x, y, o)
	check(t, err)
	z, err := r.Predict(matrix(t, 3, 1, []float64{5, 30, 55}))
	check(t, err)
	near(t, z, []float64{0, 10, 20}, 1e-12)
	boost, err := ensemble.FitGradientBoostingRegressor(ctx, x, y, ensemble.BoostingOptions{Stages: 40, LearningRate: .2, Tree: tree.Options{MaxDepth: 2}})
	check(t, err)
	z, err = boost.Predict(x)
	check(t, err)
	for i, v := range z {
		if math.Abs(v-y[i]) > .002 {
			t.Fatal(i, v, y[i])
		}
	}
}

func TestPhase2SVM(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 1, []float64{-2, -1, 1, 2})
	labels := []int{-5, -5, 7, 7}
	m, err := svm.FitClassifier(ctx, x, labels, svm.Options{Tolerance: 1e-10})
	check(t, err)
	if !m.Stats().Converged || m.SupportVectorCount() != 2 {
		t.Fatal(m.Stats(), m.SupportVectorCount())
	}
	near(t, m.Coefficients(), []float64{1}, 1e-9)
	near(t, []float64{m.Intercept()}, []float64{0}, 1e-9)
	got, err := m.Predict(x)
	check(t, err)
	wantLabels(t, got, labels)
	// RBF can separate XOR, which cannot be separated by a linear hyperplane.
	xor := matrix(t, 4, 2, []float64{-1, -1, -1, 1, 1, -1, 1, 1})
	yl := []int{0, 1, 1, 0}
	C, gamma := 10.0, 1.0
	m, err = svm.FitClassifier(ctx, xor, yl, svm.Options{Kernel: svm.RBF, C: C, Gamma: gamma, Tolerance: 1e-8})
	check(t, err)
	got, err = m.Predict(xor)
	check(t, err)
	wantLabels(t, got, yl)
	dual := m.DualCoefficients()
	sv := m.SupportVectors()
	var sum float64
	for _, b := range dual {
		sum += b
		if math.Abs(b) > C {
			t.Fatal("box constraint", b)
		}
	}
	near(t, []float64{sum}, []float64{0}, 1e-10)
	margins, err := m.DecisionFunction(xor)
	check(t, err)
	for i, v := range margins {
		manual := m.Intercept()
		for k, b := range dual {
			d := 0.0
			for j, a := range xor.Row(i) {
				d += (a - sv.At(k, j)) * (a - sv.At(k, j))
			}
			manual += b * math.Exp(-gamma*d)
		}
		near(t, []float64{v, v * (2*float64(yl[i]) - 1)}, []float64{manual, 1}, 1e-7)
	}
	// Identical points with opposite classes exercise zero-curvature updates.
	same := matrix(t, 2, 1, []float64{1, 1})
	m, err = svm.FitClassifier(ctx, same, []int{0, 1}, svm.Options{})
	check(t, err)
	near(t, m.DualCoefficients(), []float64{-1, 1}, 1e-12)
	// Soft-margin solution with contradictory, overlapping points: check all
	// KKT conditions independently, including support vectors at the box bound.
	data := matrix(t, 7, 1, []float64{-3, -2, -1, 0, 1, 2, 3})
	yy := []int{0, 0, 1, 0, 1, 1, 1}
	C = .7
	m, err = svm.FitClassifier(ctx, data, yy, svm.Options{C: C, Tolerance: 1e-9})
	check(t, err)
	margins, err = m.DecisionFunction(data)
	check(t, err)
	sv = m.SupportVectors()
	dual = m.DualCoefficients()
	for i, v := range margins {
		alpha := 0.0
		for j, b := range dual {
			if sv.At(j, 0) == data.At(i, 0) {
				alpha = math.Abs(b)
			}
		}
		margin := v * (2*float64(yy[i]) - 1)
		if alpha < 1e-8 && margin < 1-1e-7 || alpha > C-1e-8 && margin > 1+1e-7 || alpha > 1e-8 && alpha < C-1e-8 && math.Abs(margin-1) > 1e-7 {
			t.Fatal(i, alpha, margin, m.Stats())
		}
	}
	m, err = svm.FitClassifier(ctx, xor, yl, svm.Options{Kernel: svm.RBF, C: 10, MaxIterations: 1, Tolerance: 1e-12})
	wantError(t, err, learning.ErrNoConvergence)
	if m == nil || m.Stats().Converged {
		t.Fatal(m)
	}
}

func TestPhase2Density(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 1, 1, []float64{0})
	kde, err := density.FitKDE(ctx, x, density.KDEOptions{Bandwidth: 2})
	check(t, err)
	x.Set(0, 0, 100)
	q := matrix(t, 3, 1, []float64{0, 2, -2})
	z, err := kde.Density(q)
	check(t, err)
	expected := 1 / (2 * math.Sqrt(2*math.Pi))
	near(t, z, []float64{expected, expected * math.Exp(-.5), expected * math.Exp(-.5)}, 1e-12)
	// Approximate integral over a wide interval of a 1D Gaussian KDE.
	grid := make([]float64, 4001)
	for i := range grid {
		grid[i] = -20 + float64(i)*.01
	}
	z, err = kde.Density(matrix(t, len(grid), 1, grid))
	check(t, err)
	mass := 0.0
	for _, v := range z {
		mass += v * .01
	}
	near(t, []float64{mass}, []float64{1}, 1e-10)
	data := matrix(t, 6, 1, []float64{-6, -5, -4, 4, 5, 6})
	g, err := density.FitGaussianMixture(ctx, data, density.MixtureOptions{Components: 2, Seed: 12, Restarts: 5, Tolerance: 1e-10})
	check(t, err)
	means := g.Means().Data()
	slices.Sort(means)
	near(t, means, []float64{-5, 5}, 1e-8)
	near(t, g.Variances().Data(), []float64{2.0 / 3, 2.0 / 3}, 1e-8)
	near(t, g.Weights(), []float64{.5, .5}, 1e-8)
	p, err := g.PredictProba(data)
	check(t, err)
	probabilities(t, p)
	got, err := g.Predict(data)
	check(t, err)
	if got[0] != got[1] || got[1] != got[2] || got[3] != got[4] || got[4] != got[5] || got[0] == got[3] {
		t.Fatal(got)
	}
	z, err = g.ScoreSamples(data)
	check(t, err)
	avg := 0.0
	for _, v := range z {
		avg += v / float64(len(z))
	}
	near(t, []float64{avg}, []float64{g.Stats().MeanLogLikelihood}, 1e-12)
	single, err := density.FitGaussianMixture(ctx, data, density.MixtureOptions{Components: 1})
	check(t, err)
	near(t, single.Means().Data(), []float64{0}, 1e-12)
	near(t, single.Variances().Data(), []float64{154.0 / 6}, 1e-12)
	repeat, err := density.FitGaussianMixture(ctx, data, density.MixtureOptions{Components: 2, Seed: 12, Restarts: 5, Tolerance: 1e-10})
	check(t, err)
	near(t, repeat.Means().Data(), g.Means().Data(), 0)
	one, err := density.FitGaussianMixture(ctx, matrix(t, 1, 1, []float64{3}), density.MixtureOptions{VarianceFloor: .01})
	check(t, err)
	near(t, one.Variances().Data(), []float64{.01}, 1e-12)
	partial, err := density.FitGaussianMixture(ctx, data, density.MixtureOptions{Components: 2, MaxIterations: 1, Tolerance: 1e-15})
	wantError(t, err, learning.ErrNoConvergence)
	if partial == nil || partial.Stats().Converged {
		t.Fatal(partial)
	}
}

func TestPhase2Validation(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 2, 1, []float64{0, 1})
	nan := matrix(t, 2, 1, []float64{0, math.NaN()})
	invalid := dense.Matrix[float64]{}
	labels := []int{0, 1}
	y := []float64{0, 1}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err := neighbors.FitClassifier(ctx, x, labels, neighbors.Options{K: 3})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = neighbors.FitRegressor(ctx, nan, y, neighbors.Options{})
	wantError(t, err, learning.ErrNonFinite)
	_, err = neighbors.FitIndex(canceled, x, neighbors.Euclidean)
	wantError(t, err, context.Canceled)
	_, err = bayes.FitGaussian(nil, x, labels, bayes.GaussianOptions{})
	wantError(t, err, learning.ErrInvalidContext)
	_, err = bayes.FitBernoulli(ctx, matrix(t, 2, 1, []float64{0, 2}), labels, bayes.CountOptions{})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = bayes.FitMultinomial(ctx, x, labels, bayes.CountOptions{Alpha: -1})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = tree.FitClassifier(ctx, invalid, labels, tree.Options{})
	wantError(t, err, learning.ErrDimension)
	_, err = tree.FitRegressor(ctx, x, y, tree.Options{MaxDepth: -1})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = ensemble.FitForestClassifier(ctx, x, labels, ensemble.ForestOptions{Trees: -1})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = ensemble.FitForestRegressor(ctx, x, y, ensemble.ForestOptions{Tree: tree.Options{MinSamplesLeaf: -1}})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = ensemble.FitGradientBoostingRegressor(canceled, x, y, ensemble.BoostingOptions{})
	wantError(t, err, context.Canceled)
	_, err = svm.FitClassifier(ctx, x, []int{1, 1}, svm.Options{})
	wantError(t, err, learning.ErrInvalidLabel)
	_, err = svm.FitClassifier(ctx, x, labels, svm.Options{C: math.Inf(1)})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = density.FitKDE(ctx, x, density.KDEOptions{})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = density.FitGaussianMixture(ctx, x, density.MixtureOptions{Components: 3})
	wantError(t, err, learning.ErrInvalidOption)
	_, err = (&neighbors.Classifier{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	_, err = (&bayes.Classifier{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	_, err = (&tree.Regressor{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	_, err = (&ensemble.ForestClassifier{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	_, err = (&svm.Classifier{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	_, err = (&density.GaussianMixture{}).Predict(x)
	wantError(t, err, learning.ErrNotFitted)
}
