package learning_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/anomaly"
	"go-toolkit/algo/learning/clustering"
	"go-toolkit/algo/learning/decomposition"
	"go-toolkit/algo/learning/density"
	"go-toolkit/algo/learning/neighbors"
)

func TestPhase8DBSCAN(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 8, 1, []float64{-1, 0, .4, .8, 10, 10.2, 10.4, 50})
	m, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{Epsilon: 1.05, MinSamples: 3})
	check(t, err)
	wantLabels(t, m.Labels(), []int{0, 0, 0, 0, 1, 1, 1, -1})
	if m.ClusterCount() != 2 || len(m.CoreIndices()) != 6 {
		t.Fatalf("clusters=%d core=%v", m.ClusterCount(), m.CoreIndices())
	}
	q := matrix(t, 3, 1, []float64{-1, 10.1, 100})
	p, err := m.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{0, 1, -1})
	copyM := new(clustering.DBSCAN)
	roundTrip(t, m, copyM)
	p, err = copyM.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{0, 1, -1})
	all, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{Epsilon: 0, MinSamples: 2})
	check(t, err)
	roundTrip(t, all, new(clustering.DBSCAN))
	p, err = all.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{-1, -1, -1})
	_, err = clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{Epsilon: -1})
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase8Hierarchy(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 1, []float64{0, 1, 10, 12})
	for _, kind := range []clustering.Linkage{clustering.Single, clustering.Complete, clustering.Average, clustering.Ward} {
		m, err := clustering.FitAgglomerative(ctx, x, clustering.AgglomerativeOptions{Clusters: 2, Linkage: kind})
		check(t, err)
		wantLabels(t, m.Labels(), []int{0, 0, 1, 1})
		merges := m.Merges()
		if len(merges) != 3 || merges[0].Size != 2 || merges[2].Size != 4 {
			t.Fatal(merges)
		}
		last := map[clustering.Linkage]float64{clustering.Single: 9, clustering.Complete: 12, clustering.Average: 10.5, clustering.Ward: math.Sqrt(2) * 10.5}[kind]
		near(t, []float64{merges[0].Distance, merges[1].Distance, merges[2].Distance}, []float64{1, 2, last}, 1e-12)
		p, err := m.Cut(3)
		check(t, err)
		wantLabels(t, p, []int{0, 0, 1, 2})
		p, err = m.CutDistance(2)
		check(t, err)
		wantLabels(t, p, []int{0, 0, 1, 1})
		dst := new(clustering.Agglomerative)
		roundTrip(t, m, dst)
		if !reflect.DeepEqual(dst.Merges(), merges) {
			t.Fatal(dst.Merges())
		}
	}
	_, err := clustering.FitAgglomerative(ctx, x, clustering.AgglomerativeOptions{Linkage: clustering.Ward, Metric: neighbors.Manhattan})
	wantError(t, err, learning.ErrInvalidOption)
	m, err := clustering.FitAgglomerative(ctx, matrix(t, 1, 1, []float64{7}), clustering.AgglomerativeOptions{})
	check(t, err)
	roundTrip(t, m, new(clustering.Agglomerative))
}
func TestPhase8FullMixture(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{0, 0, 2, 2, 0, 2, 2, 4})
	m, err := density.FitFullGaussianMixture(ctx, x, density.FullMixtureOptions{Components: 1, Regularization: .1})
	check(t, err)
	near(t, m.Means().Data(), []float64{1, 2}, 1e-12)
	near(t, m.Covariances()[0].Data(), []float64{1.1, 1, 1, 2.1}, 1e-12)
	q := matrix(t, 1, 2, []float64{1, 2})
	s, err := m.ScoreSamples(q)
	check(t, err)
	near(t, s, []float64{-math.Log(2*math.Pi) - .5*math.Log(1.31)}, 1e-12)
	dst := new(density.FullGaussianMixture)
	roundTrip(t, m, dst)
	score, err := dst.ScoreSamples(q)
	check(t, err)
	near(t, score, s, 1e-14)
	v := []float64{}
	for _, base := range []float64{-10, 10} {
		for i := 0; i < 24; i++ {
			a := float64(i%6) - 2.5
			b := float64(i/6) - 1.5
			v = append(v, base+.2*a, base+.2*a+.1*b)
		}
	}
	x = matrix(t, 48, 2, v)
	g, err := density.FitFullGaussianMixture(ctx, x, density.FullMixtureOptions{Components: 2, Restarts: 5, Seed: 7, MaxIterations: 200})
	check(t, err)
	p, err := g.PredictProba(x)
	check(t, err)
	probabilities(t, p)
	l, err := g.Predict(x)
	check(t, err)
	if l[0] == l[24] {
		t.Fatal(l)
	}
	for i, a := range l {
		if a != l[i/24*24] {
			t.Fatal(l)
		}
	}
	roundTrip(t, g, new(density.FullGaussianMixture))
}
func TestPhase8NMF(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 6, 3, []float64{1, 0, 1, 0, 1, 2, 2, 1, 4, 3, 2, 7, 1, 3, 7, 4, 2, 8})
	m, err := decomposition.FitNMF(ctx, x, decomposition.NMFOptions{Components: 2, Restarts: 3, MaxIterations: 2500, Tolerance: 1e-6, Seed: 42})
	check(t, err)
	rec, err := m.InverseTransform(m.TrainingWeights())
	check(t, err)
	near(t, rec.Data(), x.Data(), 3e-4)
	for _, v := range m.Components().Data() {
		if v < 0 {
			t.Fatal("negative component")
		}
	}
	q := matrix(t, 2, 3, []float64{2, 3, 8, 3, 1, 5})
	w, err := m.Transform(q)
	check(t, err)
	rec, err = m.InverseTransform(w)
	check(t, err)
	near(t, rec.Data(), q.Data(), 1e-3)
	dst := new(decomposition.NMF)
	roundTrip(t, m, dst)
	w2, err := dst.Transform(q)
	check(t, err)
	near(t, w.Data(), w2.Data(), 1e-14)
	_, err = decomposition.FitNMF(ctx, matrix(t, 1, 2, []float64{-1, 2}), decomposition.NMFOptions{})
	wantError(t, err, learning.ErrInvalidOption)
	zero := matrix(t, 2, 2, []float64{0, 0, 0, 0})
	m, err = decomposition.FitNMF(ctx, zero, decomposition.NMFOptions{})
	check(t, err)
	rec, err = m.InverseTransform(m.TrainingWeights())
	check(t, err)
	near(t, rec.Data(), zero.Data(), 0)
}
func TestPhase8ICA(t *testing.T) {
	ctx := context.Background()
	e := openExec(t, false)
	var v, a, b []float64
	for i := -10; i <= 10; i++ {
		for j := -10; j <= 10; j++ {
			s1 := float64(i) / 10
			s2 := float64(j) / 10
			a = append(a, s1)
			b = append(b, s2)
			v = append(v, 4+2*s1+s2, -3+s1+3*s2)
		}
	}
	x := matrix(t, len(a), 2, v)
	m, err := decomposition.FitICA(ctx, e, x, decomposition.ICAOptions{Components: 2, Seed: 7})
	check(t, err)
	z, err := m.Transform(x)
	check(t, err)
	corr := func(k int, s []float64) float64 {
		dot, xx, yy := 0., 0., 0.
		for i, v := range s {
			w := z.At(i, k)
			dot += v * w
			xx += v * v
			yy += w * w
		}
		return math.Abs(dot / math.Sqrt(xx*yy))
	}
	if !((corr(0, a) > .99 && corr(1, b) > .99) || (corr(0, b) > .99 && corr(1, a) > .99)) {
		t.Fatalf("correlations %.4f %.4f %.4f %.4f", corr(0, a), corr(0, b), corr(1, a), corr(1, b))
	}
	rec, err := m.InverseTransform(z)
	check(t, err)
	near(t, rec.Data(), x.Data(), 1e-9)
	dst := new(decomposition.ICA)
	roundTrip(t, m, dst)
	other, err := dst.Transform(x)
	check(t, err)
	near(t, other.Data(), z.Data(), 1e-14)
	_, err = decomposition.FitICA(ctx, e, matrix(t, 3, 2, []float64{1, 2, 2, 4, 3, 6}), decomposition.ICAOptions{Components: 2})
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase8Anomaly(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 11, 2, []float64{0, 0, 0, 0, .1, .1, .1, -.1, -.1, .1, -.1, -.1, .2, 0, 0, .2, -.2, 0, 0, -.2, 10, 10})
	q := matrix(t, 2, 2, []float64{0, 0, 10, 10})
	f, err := anomaly.FitIsolationForest(ctx, x, anomaly.IsolationOptions{Trees: 200, SampleSize: 11, Contamination: .1, Seed: 19})
	check(t, err)
	s, err := f.ScoreSamples(q)
	check(t, err)
	if s[1] <= s[0] || s[1] <= .6 {
		t.Fatal(s)
	}
	p, err := f.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{0, 1})
	fc := new(anomaly.IsolationForest)
	roundTrip(t, f, fc)
	s2, err := fc.ScoreSamples(q)
	check(t, err)
	near(t, s2, s, 0)
	l, err := anomaly.FitLOF(ctx, x, anomaly.LOFOptions{K: 3, Contamination: .1})
	check(t, err)
	s = l.TrainingScores()
	if s[10] < 20 {
		t.Fatal(s)
	}
	p = l.TrainingLabels()
	if p[10] != 1 || p[0] != 0 {
		t.Fatal(p)
	}
	s, err = l.ScoreSamples(q)
	check(t, err)
	if s[1] < 20 || s[0] > 2 {
		t.Fatal(s)
	}
	p, err = l.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{0, 1})
	lc := new(anomaly.LOF)
	roundTrip(t, l, lc)
	s2, err = lc.ScoreSamples(q)
	check(t, err)
	near(t, s2, s, 0)
	duplicates, err := anomaly.FitLOF(ctx, matrix(t, 3, 1, []float64{0, 0, 0}), anomaly.LOFOptions{K: 1})
	check(t, err)
	near(t, duplicates.TrainingScores(), []float64{1, 1, 1}, 1e-12)
	r, err := anomaly.FitRobustCovariance(ctx, x, anomaly.RobustCovarianceOptions{SupportFraction: .8, Contamination: .1})
	check(t, err)
	s, err = r.ScoreSamples(q)
	check(t, err)
	if s[1] < 100 || s[0] > 1 {
		t.Fatal(s)
	}
	p, err = r.Predict(q)
	check(t, err)
	wantLabels(t, p, []int{0, 1})
	rc := new(anomaly.RobustCovariance)
	roundTrip(t, r, rc)
	s2, err = rc.ScoreSamples(q)
	check(t, err)
	near(t, s2, s, 0)
}
func TestPhase8Cancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	x := matrix(t, 2, 1, []float64{1, 2})
	_, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{})
	wantError(t, err, context.Canceled)
	_, err = clustering.FitAgglomerative(ctx, x, clustering.AgglomerativeOptions{})
	wantError(t, err, context.Canceled)
	_, err = density.FitFullGaussianMixture(ctx, x, density.FullMixtureOptions{})
	wantError(t, err, context.Canceled)
	_, err = decomposition.FitNMF(ctx, x, decomposition.NMFOptions{})
	wantError(t, err, context.Canceled)
	_, err = decomposition.FitICA(ctx, nil, x, decomposition.ICAOptions{})
	wantError(t, err, context.Canceled)
	_, err = anomaly.FitIsolationForest(ctx, x, anomaly.IsolationOptions{})
	wantError(t, err, context.Canceled)
	_, err = anomaly.FitLOF(ctx, x, anomaly.LOFOptions{})
	wantError(t, err, context.Canceled)
	_, err = anomaly.FitRobustCovariance(ctx, x, anomaly.RobustCovarianceOptions{})
	wantError(t, err, context.Canceled)
	m, err := decomposition.FitNMF(context.Background(), matrix(t, 3, 2, []float64{1, 2, 3, 4, 4, 7}), decomposition.NMFOptions{MaxIterations: 1, Tolerance: 1e-15})
	if m == nil || !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(m, err)
	}
}

// Corrupt a semantically important value while preserving valid JSON and the
// envelope. Restore must reject it without mutating the existing model.
func TestPhase8InvalidState(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 4, 2, []float64{0, 0, 1, 1, 2, 2, 4, 4})
	g, err := density.FitFullGaussianMixture(ctx, x, density.FullMixtureOptions{Components: 1})
	check(t, err)
	d, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{Epsilon: 2, MinSamples: 2})
	check(t, err)
	h, err := clustering.FitAgglomerative(ctx, x, clustering.AgglomerativeOptions{})
	check(t, err)
	f, err := anomaly.FitIsolationForest(ctx, x, anomaly.IsolationOptions{Trees: 2, Seed: 1})
	check(t, err)
	l, err := anomaly.FitLOF(ctx, x, anomaly.LOFOptions{K: 1})
	check(t, err)
	for _, tc := range []struct {
		m      binaryModel
		change func(map[string]any)
	}{
		{g, func(s map[string]any) {
			c := s["Covariances"].([]any)[0].(map[string]any)
			c["Values"].([]any)[0] = -1.0
		}},
		{d, func(s map[string]any) { s["CoreIndices"] = []int{99} }},
		{h, func(s map[string]any) { s["Merges"].([]any)[0].(map[string]any)["Left"] = 999 }},
		{f, func(s map[string]any) { s["Trees"].([]any)[0].([]any)[0].(map[string]any)["Left"] = 0 }},
		{l, func(s map[string]any) { s["Reach"].([]any)[0] = 0 }},
	} {
		raw, err := tc.m.MarshalBinary()
		check(t, err)
		var e map[string]any
		check(t, json.Unmarshal(raw, &e))
		tc.change(e["State"].(map[string]any))
		bad, err := json.Marshal(e)
		check(t, err)
		if err := tc.m.UnmarshalBinary(bad); err == nil {
			t.Fatalf("%T accepted invalid state", tc.m)
		}
		after, err := tc.m.MarshalBinary()
		check(t, err)
		if !bytes.Equal(raw, after) {
			t.Fatalf("%T modified on failed restore", tc.m)
		}
	}
}
