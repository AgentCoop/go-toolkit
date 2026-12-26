package learning_test

import (
	"bytes"
	"context"
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/ensemble"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/algo/learning/metric"
	"go-toolkit/algo/learning/modelselection"
	"go-toolkit/algo/learning/svm"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
	"math"
	"testing"
)

func TestPhase7ElasticNet(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{-1, -1, -1, 1, 1, -1, 1, 1})
	y := []float64{.8, 1.2, 4.8, 5.2}
	m, err := linear.FitLasso(ctx, x, y, linear.LassoOptions{Alpha: .5})
	check(t, err)
	near(t, m.Coefficients(), []float64{1.5, 0}, 1e-12)
	near(t, []float64{m.Intercept()}, []float64{3}, 1e-12)
	if !m.Stats().Converged {
		t.Fatal(m.Stats())
	}
	roundTrip(t, m, new(linear.ElasticNet))
	m, err = linear.FitElasticNet(ctx, x, y, linear.ElasticNetOptions{Alpha: 1, L1Ratio: .5})
	check(t, err)
	near(t, m.Coefficients(), []float64{1, 0}, 1e-12)
	m, err = linear.FitElasticNet(ctx, x, y, linear.ElasticNetOptions{})
	check(t, err)
	near(t, m.Coefficients(), []float64{2, .2}, 1e-12)
	_, err = linear.FitElasticNet(ctx, x, y, linear.ElasticNetOptions{Alpha: -1})
	wantError(t, err, learning.ErrInvalidOption)
	// Correlated columns need more than one coordinate sweep.
	x = matrix(t, 4, 2, []float64{1, 2, 2, 3, 3, 4, 4, 8})
	m, err = linear.FitLasso(ctx, x, y, linear.LassoOptions{Alpha: .01, MaxIterations: 1, Tolerance: 1e-14})
	wantError(t, err, learning.ErrNoConvergence)
	if m == nil || m.Stats().Converged {
		t.Fatal(m)
	}
}

func phase7Classes(t *testing.T) (dense.Matrix[float64], []int) {
	return matrix(t, 9, 2, []float64{-4, -4, -3, -4, -4, -3, 4, -4, 3, -4, 4, -3, 0, 4, -.5, 3, .5, 3}), []int{-5, -5, -5, 2, 2, 2, 17, 17, 17}
}
func TestPhase7Multinomial(t *testing.T) {
	ctx := context.Background()
	x, y := phase7Classes(t)
	m, err := linear.FitMultinomialLogistic(ctx, x, y, linear.MultinomialOptions{L2: .02})
	check(t, err)
	if !m.Stats().Converged {
		t.Fatal(m.Stats())
	}
	wantLabels(t, m.Classes(), []int{-5, 2, 17})
	labels, err := m.Predict(x)
	check(t, err)
	wantLabels(t, labels, y)
	p, err := m.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	l, err := metric.LogLoss(y, m.Classes(), p)
	check(t, err)
	if l >= .1 {
		t.Fatal("loss", l)
	}
	clone := new(linear.MultinomialLogistic)
	roundTrip(t, m, clone)
	after, err := clone.PredictProba(x)
	check(t, err)
	near(t, after.Data(), p.Data(), 0)
	_, err = linear.FitMultinomialLogistic(ctx, x, make([]int, x.Rows()), linear.MultinomialOptions{})
	wantError(t, err, learning.ErrInvalidLabel)
}
func TestPhase7SVM(t *testing.T) {
	ctx := context.Background()
	x, y := phase7Classes(t)
	m, err := svm.FitLinearClassifier(ctx, x, y, svm.LinearOptions{C: 10})
	check(t, err)
	labels, err := m.Predict(x)
	check(t, err)
	wantLabels(t, labels, y)
	roundTrip(t, m, new(svm.LinearClassifier))
	multi, err := svm.FitMulticlassClassifier(ctx, x, y, svm.Options{Kernel: svm.RBF})
	check(t, err)
	labels, err = multi.Predict(x)
	check(t, err)
	wantLabels(t, labels, y)
	if multi.PairCount() != 3 {
		t.Fatal(multi.PairCount())
	}
	roundTrip(t, multi, new(svm.MulticlassClassifier))
	xx := matrix(t, 5, 1, []float64{-2, -1, 0, 1, 2})
	yy := []float64{-1, 1, 3, 5, 7}
	r, err := svm.FitRegressor(ctx, xx, yy, svm.SVROptions{C: 10, Kernel: svm.Linear, Tolerance: 1e-8})
	check(t, err)
	near(t, r.Coefficients(), []float64{2}, 1e-8)
	near(t, []float64{r.Intercept()}, []float64{3}, 1e-8)
	p, err := r.Predict(xx)
	check(t, err)
	near(t, p, yy, 1e-8)
	roundTrip(t, r, new(svm.Regressor))
	// The epsilon tube reduces the optimal linear slope on this dataset.
	r, err = svm.FitRegressor(ctx, xx, yy, svm.SVROptions{C: 10, Epsilon: .5, Tolerance: 1e-8})
	check(t, err)
	near(t, r.Coefficients(), []float64{1.75}, 1e-8)
	near(t, []float64{r.Intercept()}, []float64{3}, 1e-8)
	r, err = svm.FitRegressor(ctx, xx, []float64{4, 1, 0, 1, 4}, svm.SVROptions{C: 100, Gamma: .5, Kernel: svm.RBF, Tolerance: 1e-7})
	check(t, err)
	p, err = r.Predict(xx)
	check(t, err)
	near(t, p, []float64{4, 1, 0, 1, 4}, 1e-6)
	sum := 0.
	for _, v := range r.DualCoefficients() {
		sum += v
	}
	near(t, []float64{sum}, []float64{0}, 1e-8)
	r, err = svm.FitRegressor(ctx, xx, []float64{3, 3, 3, 3, 3}, svm.SVROptions{Epsilon: 1, Kernel: svm.RBF})
	check(t, err)
	if r.SupportVectorCount() != 0 {
		t.Fatal(r.SupportVectorCount())
	}
	p, err = r.Predict(xx)
	check(t, err)
	near(t, p, []float64{3, 3, 3, 3, 3}, 0)
	roundTrip(t, r, new(svm.Regressor))
	_, err = svm.FitRegressor(ctx, xx, yy, svm.SVROptions{Epsilon: -1})
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase7WeightedAndExtraTrees(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 3, 1, []float64{0, 0, 0})
	m, err := tree.FitWeightedClassifier(ctx, x, []int{1, 2, 2}, []float64{10, 1, 1}, tree.Options{})
	check(t, err)
	p, err := m.PredictProba(x)
	check(t, err)
	near(t, p.Row(0), []float64{10. / 12, 2. / 12}, 1e-12)
	m, err = tree.FitWeightedClassifier(ctx, x, []int{1, 2, 2}, []float64{0, 1, 1}, tree.Options{})
	check(t, err)
	p, err = m.PredictProba(x)
	check(t, err)
	near(t, p.Row(0), []float64{0, 1}, 0)
	_, err = tree.FitWeightedClassifier(ctx, x, []int{1, 2, 2}, []float64{0, 0, 0}, tree.Options{})
	wantError(t, err, learning.ErrInvalidOption)
	a, y := phase7Classes(t)
	o := ensemble.ExtraTreesOptions{Trees: 32, Seed: 7, Workers: 1}
	f, err := ensemble.FitExtraTreesClassifier(ctx, a, y, o)
	check(t, err)
	v, err := f.Predict(a)
	check(t, err)
	wantLabels(t, v, y)
	o.Workers = 4
	g, err := ensemble.FitExtraTreesClassifier(ctx, a, y, o)
	check(t, err)
	fb, err := f.MarshalBinary()
	check(t, err)
	gb, err := g.MarshalBinary()
	check(t, err)
	if !bytes.Equal(fb, gb) {
		t.Fatal("worker-dependent extra trees")
	}
	roundTrip(t, f, new(ensemble.ForestClassifier))
	r, err := ensemble.FitExtraTreesRegressor(ctx, a, []float64{0, 0, 0, 1, 1, 1, 2, 2, 2}, o)
	check(t, err)
	rp, err := r.Predict(a)
	check(t, err)
	mse, err := metric.MSE([]float64{0, 0, 0, 1, 1, 1, 2, 2, 2}, rp)
	check(t, err)
	if mse >= .2 {
		t.Fatal("extra trees regression MSE", mse)
	}
	roundTrip(t, r, new(ensemble.ForestRegressor))
}
func TestPhase7HistogramTree(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 1, []float64{0, 1, 2, 3})
	b, err := tree.FitBinner(ctx, x, 4)
	check(t, err)
	if b.BinCount(0) != 4 {
		t.Fatal(b.BinCount(0))
	}
	m, err := tree.FitHistogramNewton(ctx, b, []float64{-4, -4, 4, 4}, []float64{2, 2, 2, 2}, tree.HistogramOptions{MaxDepth: 1})
	check(t, err)
	p, err := m.Predict(x)
	check(t, err)
	near(t, p, []float64{-2, -2, 2, 2}, 0)
	roundTrip(t, m, new(tree.Regressor))
	m, err = tree.FitHistogramNewton(ctx, b, []float64{-4, -4, 4, 4}, []float64{2, 2, 2, 2}, tree.HistogramOptions{MaxDepth: 1, MaxLeafValue: 1})
	check(t, err)
	p, err = m.Predict(x)
	check(t, err)
	near(t, p, []float64{-1, -1, 1, 1}, 0)
	b, err = tree.FitBinner(ctx, matrix(t, 5, 1, []float64{0, 0, 1, 2, 2}), 2)
	check(t, err)
	if b.BinCount(0) != 2 {
		t.Fatal(b.BinCount(0))
	}
	_, err = tree.FitHistogramNewton(ctx, b, []float64{0, 0, 1, 1, 1}, []float64{1, 1, 0, 1, 1}, tree.HistogramOptions{})
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase7Boosting(t *testing.T) {
	ctx := context.Background()
	x, y := phase7Classes(t)
	a, err := ensemble.FitAdaBoostClassifier(ctx, x, y, ensemble.AdaBoostOptions{Stages: 40, Seed: 9})
	check(t, err)
	v, err := a.Predict(x)
	check(t, err)
	wantLabels(t, v, y)
	p, err := a.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	roundTrip(t, a, new(ensemble.AdaBoostClassifier))
	r, err := ensemble.FitAdaBoostRegressor(ctx, x, []float64{3, 3, 3, 3, 3, 3, 3, 3, 3}, ensemble.AdaBoostOptions{Seed: 4})
	check(t, err)
	rp, err := r.Predict(x)
	check(t, err)
	near(t, rp, []float64{3, 3, 3, 3, 3, 3, 3, 3, 3}, 0)
	roundTrip(t, r, new(ensemble.AdaBoostRegressor))
	g, err := ensemble.FitGradientBoostingClassifier(ctx, x, y, ensemble.BoostingOptions{Stages: 40, LearningRate: .2})
	check(t, err)
	v, err = g.Predict(x)
	check(t, err)
	wantLabels(t, v, y)
	p, err = g.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	l, err := metric.LogLoss(y, g.Classes(), p)
	check(t, err)
	if l > .15 {
		t.Fatal(l)
	}
	roundTrip(t, g, new(ensemble.GradientBoostingClassifier))
	h, err := ensemble.FitHistogramGradientBoostingClassifier(ctx, x, y, ensemble.HistogramBoostingOptions{Stages: 20, MaxBins: 8, LearningRate: .2, Tree: tree.HistogramOptions{L2: .1}})
	check(t, err)
	v, err = h.Predict(x)
	check(t, err)
	wantLabels(t, v, y)
	p, err = h.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	l, err = metric.LogLoss(y, h.Classes(), p)
	check(t, err)
	if l > .1 {
		t.Fatal(l)
	}
	roundTrip(t, h, new(ensemble.GradientBoostingClassifier))
	xx := matrix(t, 6, 1, []float64{0, 1, 2, 3, 4, 5})
	yy := []float64{-2, -2, -2, 3, 3, 3}
	hg, err := ensemble.FitHistogramGradientBoostingRegressor(ctx, xx, yy, ensemble.HistogramBoostingOptions{Stages: 40, MaxBins: 6, LearningRate: .2})
	check(t, err)
	rp, err = hg.Predict(xx)
	check(t, err)
	near(t, rp, yy, .001)
	roundTrip(t, hg, new(ensemble.GradientBoostingRegressor))
}
func TestPhase7ModelSelectionAndCancellation(t *testing.T) {
	ctx := context.Background()
	x, y := phase7Classes(t)
	folds, err := data.StratifiedKFold(y, 3, true, 42)
	check(t, err)
	result, err := modelselection.GridSearch(ctx, x, y, folds, []float64{.01, .1}, func(ctx context.Context, x dense.Matrix[float64], y []int, l2 float64) (*linear.MultinomialLogistic, error) {
		return linear.FitMultinomialLogistic(ctx, x, y, linear.MultinomialOptions{L2: l2})
	}, metric.Accuracy[int], modelselection.Maximize)
	check(t, err)
	if result.Candidates[result.BestIndex].Result.Mean != 1 {
		t.Fatal(result)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = svm.FitLinearClassifier(cancelled, x, y, svm.LinearOptions{})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	_, err = ensemble.FitHistogramGradientBoostingClassifier(cancelled, x, y, ensemble.HistogramBoostingOptions{})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	_, err = svm.FitRegressor(ctx, matrix(t, 2, 1, []float64{0, 1}), []float64{0, math.NaN()}, svm.SVROptions{})
	wantError(t, err, learning.ErrNonFinite)
}

func TestPhase7SVRKKT(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 10, 1, []float64{-2, -1.7, -1.2, -.8, -.25, .25, .8, 1.2, 1.7, 2})
	y := []float64{1.7, 1.3, 1.4, .15, .4, .7, -.3, 1.1, 1.2, 1.8}
	o := svm.SVROptions{Kernel: svm.RBF, C: 2, Gamma: .8, Epsilon: .1, Tolerance: 1e-7}
	m, err := svm.FitRegressor(ctx, x, y, o)
	check(t, err)
	p, err := m.Predict(x)
	check(t, err)
	coeff := m.DualCoefficients()
	sup := m.SupportVectors()
	sum := 0.
	for _, v := range coeff {
		sum += v
	}
	near(t, []float64{sum}, []float64{0}, 1e-9)
	for i, r := range p {
		b := 0.
		for j, c := range coeff {
			if x.At(i, 0) == sup.At(j, 0) {
				b = c
				break
			}
		}
		res := y[i] - r
		switch {
		case b == 0:
			if math.Abs(res) > o.Epsilon+1e-6 {
				t.Fatal(i, b, res)
			}
		case b > 0:
			if res < o.Epsilon-1e-6 || b < o.C-1e-8 && res > o.Epsilon+1e-6 {
				t.Fatal(i, b, res)
			}
		default:
			if res > -o.Epsilon+1e-6 || b > -o.C+1e-8 && res < -o.Epsilon-1e-6 {
				t.Fatal(i, b, res)
			}
		}
	}
}

func TestPhase7DegenerateAndAdaR2(t *testing.T) {
	ctx := context.Background()
	b, err := tree.FitBinner(ctx, matrix(t, 8, 1, []float64{0, 1, 2, 2, 2, 2, 2, 2}), 2)
	check(t, err)
	if b.BinCount(0) != 2 {
		t.Fatal("nonconstant feature collapsed", b.BinCount(0))
	}
	r, err := svm.FitRegressor(ctx, matrix(t, 1, 1, []float64{3}), []float64{7}, svm.SVROptions{Kernel: svm.Linear})
	check(t, err)
	pred, err := r.Predict(matrix(t, 2, 1, []float64{1, 5}))
	check(t, err)
	near(t, pred, []float64{7, 7}, 0)
	x, y := make([]float64, 30), make([]float64, 30)
	for i := range x {
		x[i] = float64(i)
		if i >= 15 {
			y[i] = 5
		}
	}
	xx := matrix(t, 30, 1, x)
	m, err := ensemble.FitAdaBoostRegressor(ctx, xx, y, ensemble.AdaBoostOptions{Stages: 16, Seed: 8, Tree: tree.Options{MaxDepth: 1}})
	check(t, err)
	pred, err = m.Predict(xx)
	check(t, err)
	v, err := metric.MSE(y, pred)
	check(t, err)
	if v > 1 {
		t.Fatal(v)
	}
	roundTrip(t, m, new(ensemble.AdaBoostRegressor))
}
