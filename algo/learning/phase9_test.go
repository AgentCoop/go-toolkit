package learning_test

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"reflect"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/feature/text"
	"go-toolkit/algo/learning/linear"
	"go-toolkit/algo/learning/preprocessing"
	"go-toolkit/ds/matrix/sparse/csr"
)

func TestPhase9SparseFeatures(t *testing.T) {
	ctx := context.Background()
	docs := []string{"Free cash now now", "hello friend", "free hello", "completely unseen", ""}
	v, err := text.Fit(ctx, docs[:3], text.Options{Bigrams: true})
	check(t, err)
	for _, mode := range []text.Mode{text.Counts, text.TFIDF} {
		d, err := v.Transform(ctx, docs, mode)
		check(t, err)
		s, err := v.TransformSparse(ctx, docs, mode)
		check(t, err)
		back, err := s.Dense()
		check(t, err)
		near(t, back.Data(), d.Data(), 1e-14)
		converted, err := csr.FromDense(d)
		check(t, err)
		ar, ai, av := s.Arrays()
		br, bi, bv := converted.Arrays()
		if !reflect.DeepEqual(ar, br) || !reflect.DeepEqual(ai, bi) {
			t.Fatal(ar, ai, br, bi)
		}
		near(t, av, bv, 1e-14)
		a, b := s.RowRange(4)
		if a != b {
			t.Fatal("empty row")
		}
	}
	_, err = v.TransformSparse(ctx, nil, text.Counts)
	wantError(t, err, learning.ErrDimension)
}
func TestPhase9OnlineRegression(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{-2, 0, -1, 1, 0, 0, 1, -1, 2, 0, 0, 2})
	y := []float64{-3, -2, 1, 4, 5, -1}
	// y=2*x0-x1+1
	o := linear.OnlineOptions{LearningRate: .06, Decay: .001}
	d, err := linear.NewOnlineRegressor(2, o)
	check(t, err)
	s, err := linear.NewOnlineRegressor(2, o)
	check(t, err)
	sp, err := csr.FromDense(x)
	check(t, err)
	_, err = d.Predict(x)
	wantError(t, err, learning.ErrNotFitted)
	for i := 0; i < 100; i++ {
		check(t, d.PartialFit(ctx, x, y))
		check(t, s.PartialFitSparse(ctx, sp, y))
	}
	near(t, d.Coefficients(), []float64{2, -1}, 1e-6)
	near(t, []float64{d.Intercept()}, []float64{1}, 1e-6)
	near(t, d.Coefficients(), s.Coefficients(), 0)
	p, err := s.PredictSparse(sp)
	check(t, err)
	near(t, p, y, 1e-5)
	copyM := new(linear.OnlineRegressor)
	roundTrip(t, d, copyM)
	check(t, copyM.PartialFit(ctx, x, y))
	check(t, d.PartialFit(ctx, x, y))
	near(t, d.Coefficients(), copyM.Coefficients(), 0)
	if d.SamplesSeen() != 606 {
		t.Fatal(d.SamplesSeen())
	}
	// Check exact lazy L2 shrink against explicit reference updates.
	r, err := linear.NewOnlineRegressor(2, linear.OnlineOptions{LearningRate: .2, L2: .5, NoIntercept: true})
	check(t, err)
	w := []float64{0, 0}
	for i := 0; i < x.Rows(); i++ {
		a := x.Row(i)
		g := y[i] - math.FMA(a[1], w[1], a[0]*w[0])
		for j := range w {
			w[j] = .9*w[j] + .2*g*a[j]
		}
	}
	check(t, r.PartialFitSparse(ctx, sp, y))
	near(t, r.Coefficients(), w, 1e-14)
}
func TestPhase9OnlineLogisticPA(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{-2, 0, -1, -1, -1, 0, 1, 0, 1, 1, 2, 0})
	y := []int{0, 0, 0, 1, 1, 1}
	s, err := csr.FromDense(x)
	check(t, err)
	a, err := linear.NewOnlineLogistic(2, linear.OnlineOptions{LearningRate: .2, L2: .01})
	check(t, err)
	b, err := linear.NewOnlineLogistic(2, linear.OnlineOptions{LearningRate: .2, L2: .01})
	check(t, err)
	for i := 0; i < 50; i++ {
		check(t, a.PartialFit(ctx, x, y))
		check(t, b.PartialFitSparse(ctx, s, y))
	}
	p, err := a.Predict(x)
	check(t, err)
	wantLabels(t, p, y)
	p, err = b.PredictSparse(s)
	check(t, err)
	wantLabels(t, p, y)
	near(t, a.Coefficients(), b.Coefficients(), 0)
	prob, err := a.PredictProba(x)
	check(t, err)
	if prob[0] > .1 || prob[5] < .9 {
		t.Fatal(prob)
	}
	c := new(linear.OnlineLogistic)
	roundTrip(t, a, c)
	check(t, a.PartialFit(ctx, x, y))
	check(t, c.PartialFitSparse(ctx, s, y))
	near(t, a.Coefficients(), c.Coefficients(), 0)
	for _, variant := range []linear.PAVariant{linear.PAI, linear.PAII} {
		cl, err := linear.NewPassiveAggressiveClassifier(2, linear.PassiveAggressiveOptions{C: 10, Variant: variant, NoIntercept: true})
		check(t, err)
		for i := 0; i < 10; i++ {
			check(t, cl.PartialFitSparse(ctx, s, y))
		}
		p, err := cl.Predict(x)
		check(t, err)
		wantLabels(t, p, y)
		roundTrip(t, cl, new(linear.PassiveAggressiveClassifier))
		r, err := linear.NewPassiveAggressiveRegressor(1, linear.PassiveAggressiveOptions{C: 10, Variant: variant, NoIntercept: true})
		check(t, err)
		q := matrix(t, 1, 1, []float64{2})
		check(t, r.PartialFit(ctx, q, []float64{4}))
		want := 2.
		if variant == linear.PAII {
			want = 8 / 4.05
		}
		near(t, r.Coefficients(), []float64{want}, 1e-14)
		roundTrip(t, r, new(linear.PassiveAggressiveRegressor))
	}
}
func TestPhase9OnlineBayes(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 3, []float64{1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1})
	y := []int{10, 10, 10, 20, 20, 20}
	a := matrix(t, 3, 3, x.Data()[:9])
	b := matrix(t, 3, 3, x.Data()[9:])
	sa, err := csr.FromDense(a)
	check(t, err)
	sb, err := csr.FromDense(b)
	check(t, err)
	sx, err := csr.FromDense(x)
	check(t, err)
	type nbNew func() (*bayes.OnlineClassifier, error)
	type nbFit func() (*bayes.Classifier, error)
	for _, tc := range []struct {
		create nbNew
		batch  nbFit
	}{
		{func() (*bayes.OnlineClassifier, error) {
			return bayes.NewOnlineMultinomial(3, []int{20, 10}, bayes.CountOptions{})
		}, func() (*bayes.Classifier, error) { return bayes.FitMultinomial(ctx, x, y, bayes.CountOptions{}) }},
		{func() (*bayes.OnlineClassifier, error) {
			return bayes.NewOnlineBernoulli(3, []int{10, 20}, bayes.CountOptions{})
		}, func() (*bayes.Classifier, error) { return bayes.FitBernoulli(ctx, x, y, bayes.CountOptions{}) }},
		{func() (*bayes.OnlineClassifier, error) {
			return bayes.NewOnlineGaussian(3, []int{10, 20}, bayes.GaussianOptions{})
		}, func() (*bayes.Classifier, error) { return bayes.FitGaussian(ctx, x, y, bayes.GaussianOptions{}) }},
	} {
		m, err := tc.create()
		check(t, err)
		check(t, m.PartialFitSparse(ctx, sa, y[:3]))
		p, err := m.PredictProba(x)
		check(t, err)
		for i := 0; i < p.Rows(); i++ {
			near(t, p.Row(i), []float64{1, 0}, 0)
		}
		dst := new(bayes.OnlineClassifier)
		roundTrip(t, m, dst)
		check(t, dst.PartialFitSparse(ctx, sb, y[3:]))
		check(t, m.PartialFit(ctx, b, y[3:]))
		full, err := tc.batch()
		check(t, err)
		want, err := full.PredictProba(x)
		check(t, err)
		dp, err := m.PredictProba(x)
		check(t, err)
		sp, err := dst.PredictProbaSparse(sx)
		check(t, err)
		near(t, dp.Data(), want.Data(), 1e-10)
		near(t, sp.Data(), want.Data(), 1e-10)
		p2, err := dst.PredictSparse(sx)
		check(t, err)
		wantLabels(t, p2, y)
		if !reflect.DeepEqual(dst.ClassCounts(), []uint64{3, 3}) {
			t.Fatal(dst.ClassCounts())
		}
		roundTrip(t, dst, new(bayes.OnlineClassifier))
	}
}
func TestPhase9MiniBatch(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 2, []float64{-10, -10, -9, -10, -11, -10, 10, 10, 9, 10, 11, 10})
	o := clustering.MiniBatchOptions{Clusters: 2, Seed: 42, BatchSize: 3, Epochs: 15}
	m, err := clustering.FitMiniBatchKMeans(ctx, x, o)
	check(t, err)
	p, err := m.Predict(x)
	check(t, err)
	if p[0] == p[3] || p[0] != p[1] || p[0] != p[2] || p[3] != p[4] || p[3] != p[5] {
		t.Fatal(p)
	}
	if m.SamplesSeen() != 90 || m.BatchesSeen() != 30 {
		t.Fatal(m.SamplesSeen(), m.BatchesSeen())
	}
	v, err := m.Inertia(x)
	check(t, err)
	if v > 30 {
		t.Fatal(v, m.Centers().Data())
	}
	r := new(clustering.MiniBatchKMeans)
	roundTrip(t, m, r)
	check(t, r.PartialFit(ctx, x))
	check(t, m.PartialFit(ctx, x))
	near(t, r.Centers().Data(), m.Centers().Data(), 0)
	cold, err := clustering.NewMiniBatchKMeans(2, o)
	check(t, err)
	roundTrip(t, cold, new(clustering.MiniBatchKMeans))
	err = cold.PartialFit(ctx, matrix(t, 1, 2, []float64{1, 2}))
	wantError(t, err, learning.ErrDimension)
}
func TestPhase9OnlineScaler(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 3, []float64{0, 1, 4, 2, 3, 4, 0, 5, 4, 2, 7, 4})
	a := matrix(t, 2, 3, x.Data()[:6])
	b := matrix(t, 2, 3, x.Data()[6:])
	sa, err := csr.FromDense(a)
	check(t, err)
	sb, err := csr.FromDense(b)
	check(t, err)
	sx, err := csr.FromDense(x)
	check(t, err)
	m, err := preprocessing.NewOnlineStandardScaler(3, preprocessing.OnlineStandardScalerOptions{})
	check(t, err)
	check(t, m.PartialFit(ctx, a))
	check(t, m.PartialFit(ctx, b))
	near(t, m.Mean(), []float64{1, 4, 4}, 1e-14)
	near(t, m.Scale(), []float64{1, math.Sqrt(5), 1}, 1e-14)
	d, err := m.Transform(x)
	check(t, err)
	back, err := m.InverseTransform(d)
	check(t, err)
	near(t, back.Data(), x.Data(), 1e-14)
	dst := new(preprocessing.OnlineStandardScaler)
	roundTrip(t, m, dst)
	s, err := preprocessing.NewOnlineStandardScaler(3, preprocessing.OnlineStandardScalerOptions{NoCenter: true})
	check(t, err)
	check(t, s.PartialFitSparse(ctx, sa))
	check(t, s.PartialFitSparse(ctx, sb))
	near(t, s.Mean(), m.Mean(), 1e-14)
	near(t, s.Scale(), m.Scale(), 1e-14)
	sp, err := s.TransformSparse(sx)
	check(t, err)
	df, err := sp.Dense()
	check(t, err)
	d, err = s.Transform(x)
	check(t, err)
	near(t, df.Data(), d.Data(), 1e-14)
	_, err = m.TransformSparse(sx)
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase9IncrementalPCA(t *testing.T) {
	ctx := context.Background()
	e := openExec(t, false)
	// Shifted batches require the between-batch covariance correction.
	x := matrix(t, 6, 3, []float64{0, 0, 1, 1, 2, 0, 2, 4, 1, 8, 2, 0, 9, 4, 2, 10, 6, 1})
	a := matrix(t, 3, 3, x.Data()[:9])
	b := matrix(t, 3, 3, x.Data()[9:])
	m, err := decomposition.NewIncrementalPCA(3, decomposition.IncrementalPCAOptions{Components: 3})
	check(t, err)
	check(t, m.PartialFit(ctx, e, a))
	dst := new(decomposition.IncrementalPCA)
	roundTrip(t, m, dst)
	check(t, m.PartialFit(ctx, e, b))
	check(t, dst.PartialFit(ctx, e, b))
	p, err := decomposition.FitPCA(ctx, e, x, decomposition.PCAOptions{Components: 3})
	check(t, err)
	near(t, m.Mean(), p.Mean(), 1e-10)
	near(t, m.ExplainedVariance(), p.ExplainedVariance(), 1e-8)
	near(t, m.ExplainedVarianceRatio(), p.ExplainedVarianceRatio(), 1e-8)
	near(t, m.Components().Data(), dst.Components().Data(), 1e-12)
	z, err := m.Transform(x)
	check(t, err)
	back, err := m.InverseTransform(z)
	check(t, err)
	near(t, back.Data(), x.Data(), 1e-8)
	roundTrip(t, m, new(decomposition.IncrementalPCA))
	// With a rank-one data stream, keeping just one component is sufficient.
	m, err = decomposition.NewIncrementalPCA(3, decomposition.IncrementalPCAOptions{Components: 1})
	check(t, err)
	for _, v := range []float64{-2, -1, 0, 1, 2} {
		check(t, m.PartialFit(ctx, e, matrix(t, 1, 3, []float64{v, 2 * v, 3 * v})))
	}
	near(t, m.ExplainedVariance(), []float64{35}, 1e-8)
	near(t, m.ExplainedVarianceRatio(), []float64{1}, 1e-8)
}
func TestPhase9AtomicUpdates(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 2, 1, []float64{1, 2})
	y := []int{0, 1}
	cl, err := linear.NewOnlineLogistic(1, linear.OnlineOptions{})
	check(t, err)
	check(t, cl.PartialFit(ctx, x, y))
	nb, err := bayes.NewOnlineBernoulli(1, []int{0, 1}, bayes.CountOptions{})
	check(t, err)
	check(t, nb.PartialFit(ctx, matrix(t, 2, 1, []float64{0, 1}), y))
	k, err := clustering.NewMiniBatchKMeans(1, clustering.MiniBatchOptions{Clusters: 2})
	check(t, err)
	check(t, k.PartialFit(ctx, x))
	scaled, err := preprocessing.NewOnlineStandardScaler(1, preprocessing.OnlineStandardScalerOptions{})
	check(t, err)
	check(t, scaled.PartialFit(ctx, x))
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	tests := []struct {
		model  binaryModel
		fail   func() error
		want   error
		mutate func(map[string]any)
	}{
		{cl, func() error { return cl.PartialFit(ctx, x, []int{0, 2}) }, learning.ErrInvalidLabel, func(s map[string]any) { s["Scale"] = 0 }},
		{nb, func() error { return nb.PartialFit(ctx, x, y) }, learning.ErrInvalidOption, func(s map[string]any) { s["Seen"] = 0 }},
		{k, func() error { return k.PartialFit(cancelled, x) }, context.Canceled, func(s map[string]any) { s["Batches"] = 999 }},
		{scaled, func() error { return scaled.PartialFit(cancelled, x) }, context.Canceled, func(s map[string]any) { s["Moments"].([]any)[0].(map[string]any)["M2"] = -1 }},
	}
	for _, tc := range tests {
		before, err := tc.model.MarshalBinary()
		check(t, err)
		wantError(t, tc.fail(), tc.want)
		after, err := tc.model.MarshalBinary()
		check(t, err)
		if !bytes.Equal(before, after) {
			t.Fatalf("%T update mutated state", tc.model)
		}
		var e map[string]any
		check(t, json.Unmarshal(before, &e))
		tc.mutate(e["State"].(map[string]any))
		bad, err := json.Marshal(e)
		check(t, err)
		if err := tc.model.UnmarshalBinary(bad); err == nil {
			t.Fatalf("%T accepted corrupt state", tc.model)
		}
		after, err = tc.model.MarshalBinary()
		check(t, err)
		if !bytes.Equal(before, after) {
			t.Fatalf("%T failed restore mutated state", tc.model)
		}
	}
}
func TestPhase9SparseHugeVocabulary(t *testing.T) {
	// Would require a 64MB dense batch; the sparse model sees only 2 entries.
	s, err := csr.New(2, 4_000_000, []int{0, 1, 2}, []int{7, 3_999_999}, []float64{1, 1})
	check(t, err)
	m, err := linear.NewOnlineLogistic(s.Cols(), linear.OnlineOptions{LearningRate: 1, NoIntercept: true})
	check(t, err)
	check(t, m.PartialFitSparse(context.Background(), s, []int{1, 0}))
	p, err := m.PredictSparse(s)
	check(t, err)
	wantLabels(t, p, []int{1, 0})
}
