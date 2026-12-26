package learning_test

import (
	"bytes"
	"context"
	"encoding"
	"errors"
	"math"
	"reflect"
	"slices"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/calibration"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/density"
	"go-toolkit/algo/learning/ensemble"
	"go-toolkit/algo/learning/feature"
	"go-toolkit/algo/learning/feature/selection"
	"go-toolkit/algo/learning/feature/text"
	"go-toolkit/algo/learning/inspection"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/metric"
	"go-toolkit/algo/learning/modelselection"
	"go-toolkit/algo/learning/neighbors"
	"go-toolkit/algo/learning/persistence"
	"go-toolkit/algo/learning/pipeline"
	"go-toolkit/algo/learning/preprocessing"
	"go-toolkit/algo/learning/svm"
	"go-toolkit/algo/learning/tree"
	"go-toolkit/ds/matrix/dense"
)

func TestPhase6Data(t *testing.T) {
	verify := func(fs []data.Fold, n int) {
		t.Helper()
		all := make([]int, n)
		for _, f := range fs {
			seen := make([]bool, n)
			for _, p := range [][]int{f.Train, f.Test} {
				for _, i := range p {
					if i < 0 || i >= n || seen[i] {
						t.Fatal(f)
					}
					seen[i] = true
				}
			}
			for _, i := range f.Test {
				all[i]++
			}
			if len(f.Train)+len(f.Test) != n {
				t.Fatal(f)
			}
		}
		for _, n := range all {
			if n != 1 {
				t.Fatal(all)
			}
		}
	}
	f, err := data.KFold(11, 3, true, 42)
	check(t, err)
	verify(f, 11)
	g, err := data.KFold(11, 3, true, 42)
	check(t, err)
	if !reflect.DeepEqual(f, g) {
		t.Fatal("not deterministic")
	}
	labels := []int{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}
	f, err = data.StratifiedKFold(labels, 3, true, 7)
	check(t, err)
	verify(f, len(labels))
	for _, fold := range f {
		seen := map[int]bool{}
		for _, j := range fold.Test {
			seen[labels[j]] = true
		}
		if len(seen) != 3 {
			t.Fatal(fold)
		}
	}
	groups := []string{"a", "a", "a", "b", "b", "c", "d", "d", "e"}
	f, err = data.GroupKFold(groups, 3)
	check(t, err)
	verify(f, len(groups))
	for _, fold := range f {
		seen := map[string]bool{}
		for _, i := range fold.Train {
			seen[groups[i]] = true
		}
		for _, i := range fold.Test {
			if seen[groups[i]] {
				t.Fatal("group leakage")
			}
		}
	}
	f, err = data.TimeSeriesSplit(15, data.TimeSeriesOptions{Splits: 3, TestSize: 3, Gap: 1, MaxTrainSize: 4})
	check(t, err)
	for _, fold := range f {
		if len(fold.Train) > 4 || fold.Train[len(fold.Train)-1]+2 != fold.Test[0] || len(fold.Test) != 3 {
			t.Fatal(fold)
		}
	}
	w, err := data.WeightedSample([]float64{0, 1, 0}, 20, 42)
	check(t, err)
	for _, v := range w {
		if v != 1 {
			t.Fatal(w)
		}
	}
	_, err = data.KFold(4, 5, true, 0)
	wantError(t, err, learning.ErrDimension)
}

func TestPhase6Preprocessing(t *testing.T) {
	x := matrix(t, 5, 2, []float64{1, 0, 2, 0, 3, 0, 4, 0, 100, 0})
	robust, err := preprocessing.FitRobustScaler(x)
	check(t, err)
	near(t, robust.Center(), []float64{3, 0}, 0)
	near(t, robust.Scale(), []float64{2, 1}, 0)
	a, err := robust.Transform(x)
	check(t, err)
	near(t, a.Data(), []float64{-1, 0, -.5, 0, 0, 0, .5, 0, 48.5, 0}, 0)
	b, err := robust.InverseTransform(a)
	check(t, err)
	near(t, b.Data(), x.Data(), 0)
	abs, err := preprocessing.FitMaxAbsScaler(x)
	check(t, err)
	a, err = abs.Transform(x)
	check(t, err)
	near(t, a.Data(), []float64{.01, 0, .02, 0, .03, 0, .04, 0, 1, 0}, 1e-14)
	im, err := preprocessing.FitMedianImputer(matrix(t, 3, 1, []float64{2, math.NaN(), 8}))
	check(t, err)
	a, err = im.Transform(matrix(t, 2, 1, []float64{math.NaN(), 2}))
	check(t, err)
	near(t, a.Data(), []float64{5, 2}, 0)
	q, err := preprocessing.FitQuantileTransformer(matrix(t, 4, 1, []float64{0, 0, 2, 4}))
	check(t, err)
	a, err = q.Transform(matrix(t, 4, 1, []float64{-1, 0, 1, 5}))
	check(t, err)
	near(t, a.Data(), []float64{0, 1. / 6, 5. / 12, 1}, 1e-14)
	sel, err := selection.FitVarianceThreshold(x, 0)
	check(t, err)
	a, err = sel.Transform(x)
	check(t, err)
	near(t, a.Data(), []float64{1, 2, 3, 4, 100}, 0)
	poly, err := feature.FitPolynomial(matrix(t, 1, 2, []float64{2, 3}), feature.PolynomialOptions{Degree: 2, IncludeBias: true})
	check(t, err)
	a, err = poly.Transform(matrix(t, 1, 2, []float64{2, 3}))
	check(t, err)
	near(t, a.Data(), []float64{1, 2, 3, 4, 6, 9}, 0)
}

func TestPhase6Metrics(t *testing.T) {
	c, err := metric.ConfusionMatrix([]int{1, 1, 2, 3}, []int{1, 2, 2, 3})
	check(t, err)
	wantLabels(t, c.Classes(), []int{1, 2, 3})
	m, err := c.Average(metric.Micro)
	check(t, err)
	near(t, []float64{m.F1}, []float64{.75}, 0)
	m, err = c.Average(metric.Macro)
	check(t, err)
	near(t, []float64{m.F1}, []float64{7. / 9}, 1e-12)
	v, err := metric.LogLoss([]int{2, 1}, []int{1, 2}, matrix(t, 2, 2, []float64{.2, .8, .9, .1}))
	check(t, err)
	near(t, []float64{v}, []float64{-math.Log(.8*.9) / 2}, 1e-12)
	v, err = metric.AveragePrecision([]int{1, 0, 1, 0}, []float64{3, 2, 1, 0})
	check(t, err)
	near(t, []float64{v}, []float64{5. / 6}, 1e-12)
	v, err = metric.AveragePrecision([]int{1, 0}, []float64{1, 1})
	check(t, err)
	near(t, []float64{v}, []float64{.5}, 0)
	v, err = metric.PRAUC([]int{1, 0, 1, 0}, []float64{3, 2, 1, 0})
	check(t, err)
	near(t, []float64{v}, []float64{19. / 24}, 1e-12)
	v, err = metric.AdjustedRandIndex([]int{1, 1, 2, 2}, []int{-1, -1, 7, 7})
	check(t, err)
	near(t, []float64{v}, []float64{1}, 0)
	v, err = metric.AdjustedRandIndex([]int{1, 1, 2, 2}, []int{1, 2, 1, 2})
	check(t, err)
	near(t, []float64{v}, []float64{-.5}, 1e-12)
	s, err := metric.SilhouetteSamples(matrix(t, 4, 1, []float64{0, 1, 10, 11}), []int{0, 0, 1, 1})
	check(t, err)
	near(t, s, []float64{1 - 1/10.5, 1 - 1/9.5, 1 - 1/9.5, 1 - 1/10.5}, 1e-12)
	v, err = metric.NDCG([]float64{3, 2, 1}, 3)
	check(t, err)
	near(t, []float64{v}, []float64{1}, 0)
	v, err = metric.MeanAveragePrecisionAtK([][]int{{1, 0, 1}, {0, 1, 0}}, 3)
	check(t, err)
	near(t, []float64{v}, []float64{2. / 3}, 1e-12)
}

func TestPhase6PipelineSearch(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 8, 1, []float64{-5, -4, -3, -2, 2, 3, 4, 5})
	y := []int{0, 0, 0, 0, 1, 1, 1, 1}
	folds, err := data.StratifiedKFold(y, 2, true, 9)
	check(t, err)
	fit := func(ctx context.Context, x dense.Matrix[float64], y []int, k int) (*pipeline.Model[int, *neighbors.Classifier], error) {
		return pipeline.Fit(ctx, x, y, func(ctx context.Context, x dense.Matrix[float64], y []int) (*neighbors.Classifier, error) {
			return neighbors.FitClassifier(ctx, x, y, neighbors.Options{K: k})
		}, pipeline.Adapt(preprocessing.FitStandardScaler))
	}
	score := metric.Accuracy[int]
	s, err := modelselection.GridSearch(ctx, x, y, folds, []int{1, 3}, fit, score, modelselection.Maximize)
	check(t, err)
	if s.BestIndex != 0 || s.Candidates[0].Result.Mean != 1 {
		t.Fatal(s)
	}
	r, err := modelselection.RandomSearch(ctx, x, y, folds, []int{1, 2, 3}, 2, 42, fit, score, modelselection.Maximize)
	check(t, err)
	r2, err := modelselection.RandomSearch(ctx, x, y, folds, []int{1, 2, 3}, 2, 42, fit, score, modelselection.Maximize)
	check(t, err)
	if !reflect.DeepEqual(r, r2) {
		t.Fatal(r, r2)
	}
	f := func(ctx context.Context, x dense.Matrix[float64], y []int) (*pipeline.Model[int, *neighbors.Classifier], error) {
		return fit(ctx, x, y, 1)
	}
	curve, err := modelselection.LearningCurve(ctx, x, y, folds, []int{2, 4}, f, score)
	check(t, err)
	if len(curve) != 2 || curve[1].Validation.Mean != 1 {
		t.Fatal(curve)
	}
	g, err := modelselection.ParameterGrid(map[string][]int{"b": {3, 4}, "a": {1, 2}})
	check(t, err)
	if len(g) != 4 || g[1]["a"] != 1 || g[1]["b"] != 4 {
		t.Fatal(g)
	}
	_, err = modelselection.CrossValidate(ctx, x, y, []data.Fold{{Train: []int{0, 1}, Test: []int{1, 2}}}, f, score)
	wantError(t, err, learning.ErrDimension)
	c, cancel := context.WithCancel(ctx)
	cancel()
	_, err = modelselection.CrossValidate(c, x, y, folds, f, score)
	wantError(t, err, context.Canceled)
	// The stage sees only training, not held-out values.
	var seen []float64
	stage := func(v dense.Matrix[float64]) (pipeline.Transformer, error) {
		m, err := preprocessing.FitStandardScaler(v)
		if err == nil {
			seen = append(seen, m.Mean()[0])
		}
		return m, err
	}
	f2 := func(ctx context.Context, x dense.Matrix[float64], y []int) (*pipeline.Model[int, *neighbors.Classifier], error) {
		return pipeline.Fit(ctx, x, y, func(ctx context.Context, x dense.Matrix[float64], y []int) (*neighbors.Classifier, error) {
			return neighbors.FitClassifier(ctx, x, y, neighbors.Options{K: 1})
		}, stage)
	}
	_, err = modelselection.CrossValidate(ctx, x, y, []data.Fold{{Train: []int{0, 1, 4, 5}, Test: []int{6, 7}}}, f2, score)
	check(t, err)
	near(t, seen, []float64{-1}, 0)
}

type binaryModel interface {
	encoding.BinaryMarshaler
	encoding.BinaryUnmarshaler
}

func roundTrip(t *testing.T, m, dst binaryModel) {
	t.Helper()
	var buf bytes.Buffer
	check(t, persistence.Save(&buf, m))
	original := slices.Clone(buf.Bytes())
	check(t, persistence.Load(&buf, dst, 0))
	b, err := dst.MarshalBinary()
	check(t, err)
	if !bytes.Equal(b, original) {
		t.Fatalf("round-trip state differs for %T", m)
	}
	if err := persistence.Load(bytes.NewReader(original), dst, 1); !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
	if err := dst.UnmarshalBinary([]byte(`{"Version":999,"Kind":"invalid","State":{}}`)); err == nil {
		t.Fatal("accepted invalid version")
	}
	after, err := dst.MarshalBinary()
	check(t, err)
	if !bytes.Equal(after, b) {
		t.Fatal("mutated on failure")
	}
}
func TestPhase6Persistence(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{0, 1, 1, 0, 1, 1, 8, 9, 9, 8, 9, 9})
	y := []int{0, 0, 0, 1, 1, 1}
	r := []float64{0, 1, 2, 3, 4, 5}
	b, err := bayes.FitGaussian(ctx, x, y, bayes.GaussianOptions{})
	check(t, err)
	roundTrip(t, b, new(bayes.Classifier))
	b, err = bayes.FitMultinomial(ctx, x, y, bayes.CountOptions{})
	check(t, err)
	roundTrip(t, b, new(bayes.Classifier))
	xbin := matrix(t, 6, 1, []float64{0, 0, 0, 1, 1, 1})
	b, err = bayes.FitBernoulli(ctx, xbin, y, bayes.CountOptions{})
	check(t, err)
	roundTrip(t, b, new(bayes.Classifier))
	idx, err := neighbors.FitIndex(ctx, x, neighbors.Euclidean)
	check(t, err)
	roundTrip(t, idx, new(neighbors.Index))
	nc, err := neighbors.FitClassifier(ctx, x, y, neighbors.Options{K: 1})
	check(t, err)
	roundTrip(t, nc, new(neighbors.Classifier))
	nr, err := neighbors.FitRegressor(ctx, x, r, neighbors.Options{})
	check(t, err)
	roundTrip(t, nr, new(neighbors.Regressor))
	tc, err := tree.FitClassifier(ctx, x, y, tree.Options{})
	check(t, err)
	tc2 := new(tree.Classifier)
	roundTrip(t, tc, tc2)
	v, err := tc2.Predict(x)
	check(t, err)
	wantLabels(t, v, y)
	tr, err := tree.FitRegressor(ctx, x, r, tree.Options{})
	check(t, err)
	roundTrip(t, tr, new(tree.Regressor))
	fc, err := ensemble.FitForestClassifier(ctx, x, y, ensemble.ForestOptions{Trees: 5, Seed: 9})
	check(t, err)
	roundTrip(t, fc, new(ensemble.ForestClassifier))
	fr, err := ensemble.FitForestRegressor(ctx, x, r, ensemble.ForestOptions{Trees: 5, Seed: 9})
	check(t, err)
	roundTrip(t, fr, new(ensemble.ForestRegressor))
	gb, err := ensemble.FitGradientBoostingRegressor(ctx, x, r, ensemble.BoostingOptions{Stages: 4})
	check(t, err)
	roundTrip(t, gb, new(ensemble.GradientBoostingRegressor))
	sv, err := svm.FitClassifier(ctx, x, y, svm.Options{Kernel: svm.RBF})
	if !errors.Is(err, learning.ErrNoConvergence) {
		check(t, err)
	}
	roundTrip(t, sv, new(svm.Classifier))
	sv, err = svm.FitClassifier(ctx, x, y, svm.Options{Kernel: svm.Linear})
	if !errors.Is(err, learning.ErrNoConvergence) {
		check(t, err)
	}
	roundTrip(t, sv, new(svm.Classifier))
	kde, err := density.FitKDE(ctx, x, density.KDEOptions{Bandwidth: 1})
	check(t, err)
	roundTrip(t, kde, new(density.KDE))
	gm, err := density.FitGaussianMixture(ctx, x, density.MixtureOptions{Seed: 4})
	if !errors.Is(err, learning.ErrNoConvergence) {
		check(t, err)
	}
	roundTrip(t, gm, new(density.GaussianMixture))
	e := openExec(t, false)
	lr, err := linear.FitRegression(ctx, e, x, r, linear.RegressionOptions{})
	check(t, err)
	roundTrip(t, lr, new(linear.Regression))
	lg, err := linear.FitLogistic(ctx, e, x, y, linear.LogisticOptions{L2: 1})
	if !errors.Is(err, learning.ErrNoConvergence) {
		check(t, err)
	}
	roundTrip(t, lg, new(linear.Logistic))
	km, err := clustering.FitKMeans(ctx, e, x, clustering.KMeansOptions{Clusters: 2, Seed: 4})
	if !errors.Is(err, learning.ErrNoConvergence) {
		check(t, err)
	}
	roundTrip(t, km, new(clustering.KMeans))
	pc, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{})
	check(t, err)
	roundTrip(t, pc, new(decomposition.PCA))
	sc, err := preprocessing.FitStandardScaler(x)
	check(t, err)
	roundTrip(t, sc, new(preprocessing.StandardScaler))
	q, err := preprocessing.FitQuantileTransformer(x)
	check(t, err)
	roundTrip(t, q, new(preprocessing.QuantileTransformer))
	// A malformed tree must not cause an infinite traversal or overwrite state.
	invalid := []byte(`{"Version":1,"Kind":"tree.classifier","State":{"Features":2,"Classes":[0,1],"Nodes":[{"Feature":0,"Threshold":1,"Left":0,"Right":0,"Value":0,"Probs":null}]}}`)
	if err := tc2.UnmarshalBinary(invalid); err == nil {
		t.Fatal("accepted cyclic tree")
	}
	v, err = tc2.Predict(x)
	check(t, err)
	wantLabels(t, v, y)
}

func TestPhase6CalibrationInspection(t *testing.T) {
	ctx := context.Background()
	scores := []float64{-4, -2, -1, 1, 2, 4}
	labels := []int{0, 0, 0, 1, 1, 1}
	p, err := calibration.FitPlatt(ctx, scores, labels, calibration.PlattOptions{})
	check(t, err)
	v, err := p.Predict(scores)
	check(t, err)
	if !(v[0] < v[1] && v[2] < .5 && v[3] > .5 && v[4] < v[5]) {
		t.Fatal(v)
	}
	i, err := calibration.FitIsotonic([]float64{0, 1, 2, 3}, []int{0, 1, 0, 1})
	check(t, err)
	v, err = i.Predict([]float64{-1, 0, 1.5, 3, 4})
	check(t, err)
	near(t, v, []float64{0, 0, .5, 1, 1}, 0)
	x := matrix(t, 6, 2, []float64{0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1})
	predict := func(x dense.Matrix[float64]) ([]int, error) {
		out := make([]int, x.Rows())
		for j := range out {
			out[j] = int(x.At(j, 0))
		}
		return out, nil
	}
	importance, err := inspection.PermutationImportance(ctx, x, labels, predict, metric.Accuracy[int], 10, 42, false)
	check(t, err)
	if importance[0].Mean <= 0 || importance[1].Mean != 0 {
		t.Fatal(importance)
	}
}

func TestPhase6PipelinePersistence(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{-3, 1, -2, math.NaN(), -1, 2, 1, 1, 2, 2, 3, math.NaN()})
	y := []int{0, 0, 0, 1, 1, 1}
	fit := func(ctx context.Context, x dense.Matrix[float64], y []int) (*neighbors.Classifier, error) {
		return neighbors.FitClassifier(ctx, x, y, neighbors.Options{K: 1})
	}
	m, err := pipeline.Fit(ctx, x, y, fit, pipeline.Adapt(preprocessing.FitMedianImputer), pipeline.Adapt(preprocessing.FitStandardScaler))
	check(t, err)
	b, err := m.MarshalBinary()
	check(t, err)
	restored, err := pipeline.RestoreModel[int](b, func() *neighbors.Classifier { return new(neighbors.Classifier) }, pipeline.AdaptRestore(func() *preprocessing.MedianImputer { return new(preprocessing.MedianImputer) }), pipeline.AdaptRestore(func() *preprocessing.StandardScaler { return new(preprocessing.StandardScaler) }))
	check(t, err)
	a, err := m.Predict(x)
	check(t, err)
	v, err := restored.Predict(x)
	check(t, err)
	wantLabels(t, v, a)
	_, err = pipeline.RestoreModel[int](b, func() *neighbors.Classifier { return new(neighbors.Classifier) }, pipeline.AdaptRestore(func() *preprocessing.StandardScaler { return new(preprocessing.StandardScaler) }), pipeline.AdaptRestore(func() *preprocessing.MedianImputer { return new(preprocessing.MedianImputer) }))
	if err == nil {
		t.Fatal("wrong stage order accepted")
	}
	p, err := feature.FitPolynomial(matrix(t, 1, 2, []float64{2, 3}), feature.PolynomialOptions{Degree: 3, IncludeBias: true})
	check(t, err)
	roundTrip(t, p, new(feature.Polynomial))
	s, err := selection.FitVarianceThreshold(matrix(t, 2, 2, []float64{0, 1, 2, 1}), 0)
	check(t, err)
	roundTrip(t, s, new(selection.VarianceThreshold))
	cal, err := calibration.FitIsotonic([]float64{0, 1, 2}, []int{0, 0, 1})
	check(t, err)
	roundTrip(t, cal, new(calibration.Isotonic))
	pcal, err := calibration.FitPlatt(ctx, []float64{-2, -1, 1, 2}, []int{0, 0, 1, 1}, calibration.PlattOptions{})
	check(t, err)
	roundTrip(t, pcal, new(calibration.Platt))
	tx, err := text.Fit(ctx, []string{"hello there", "hello world"}, text.Options{})
	check(t, err)
	roundTrip(t, tx, new(text.Vectorizer))
}

func TestPhase6Losses(t *testing.T) {
	v, err := loss.Hinge([]float64{-1, 1}, []float64{-2, -1})
	check(t, err)
	near(t, []float64{v}, []float64{1}, 0)
	v, err = loss.Quantile([]float64{1, 1}, []float64{0, 3}, .75)
	check(t, err)
	near(t, []float64{v}, []float64{.625}, 0)
	v, err = loss.LogCosh([]float64{0, 0}, []float64{1, 1000})
	check(t, err)
	near(t, []float64{v}, []float64{(math.Log(math.Cosh(1)) + 1000 - math.Ln2) / 2}, 1e-12)
}
