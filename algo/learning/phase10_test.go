package learning_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"testing"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/gaussianprocess"
	"go-toolkit/algo/learning/sequence"
	"go-toolkit/ds/matrix/dense"
)

func TestPhase10GaussianProcessRegression(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 1, 1, []float64{0})
	o := gaussianprocess.RegressionOptions{Kernel: gaussianprocess.Kernel{Variance: 2, LengthScale: 1}, Mean: 1, NoiseVariance: .5, Jitter: 1e-10}
	m, err := gaussianprocess.FitRegression(ctx, x, []float64{3}, o)
	check(t, err)
	q := matrix(t, 3, 1, []float64{0, 1, 100})
	mu, v, err := m.PredictDistribution(q, false)
	check(t, err)
	d := 2.5 + o.Jitter
	k := 2 * math.Exp(-.5)
	near(t, mu, []float64{1 + 4/d, 1 + 2*k/d, 1}, 1e-12)
	near(t, v, []float64{2 - 4/d, 2 - k*k/d, 2}, 1e-12)
	c, err := m.PredictCovariance(ctx, q, false)
	check(t, err)
	near(t, []float64{c.At(0, 0), c.At(1, 1), c.At(2, 2), c.At(0, 1), c.At(1, 0)}, []float64{v[0], v[1], v[2], k - 2*k/d, k - 2*k/d}, 1e-12)
	_, ov, err := m.PredictDistribution(q, true)
	check(t, err)
	for i, a := range ov {
		near(t, []float64{a}, []float64{v[i] + .5}, 1e-12)
	}
	near(t, []float64{m.LogMarginalLikelihood()}, []float64{-.5 * (4/d + math.Log(d) + math.Log(2*math.Pi))}, 1e-12)
	dst := new(gaussianprocess.Regressor)
	roundTrip(t, m, dst)
	p, err := dst.Predict(q)
	check(t, err)
	near(t, p, mu, 1e-14)
	for _, kind := range []gaussianprocess.KernelKind{gaussianprocess.RBF, gaussianprocess.Matern32, gaussianprocess.Matern52, gaussianprocess.Linear} {
		kernel := gaussianprocess.Kernel{Kind: kind, Variance: 2, LengthScale: 1}
		v, err := kernel.Evaluate([]float64{1, 2}, []float64{1, 2})
		check(t, err)
		want := 2.
		if kind == gaussianprocess.Linear {
			want = 10
		}
		near(t, []float64{v}, []float64{want}, 1e-14)
	}
}
func TestPhase10GaussianProcessClassification(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 8, 1, []float64{-3, -2, -1, -.5, .5, 1, 2, 3})
	y := []int{0, 0, 0, 0, 1, 1, 1, 1}
	o := gaussianprocess.ClassificationOptions{Kernel: gaussianprocess.Kernel{Kind: gaussianprocess.Matern32, Variance: 4, LengthScale: 1.5}}
	m, err := gaussianprocess.FitClassification(ctx, x, y, o)
	check(t, err)
	p, err := m.Predict(x)
	check(t, err)
	wantLabels(t, p, y)
	q := matrix(t, 3, 1, []float64{-2, 2, 100})
	s, err := m.PredictProba(q)
	check(t, err)
	if s[0] >= .35 || s[1] <= .65 || math.Abs(s[2]-.5) > 1e-10 {
		t.Fatal(s, m.Stats())
	}
	_, v, err := m.LatentDistribution(q)
	check(t, err)
	if v[0] < 0 || v[0] >= v[2] || math.Abs(v[2]-4) > 1e-10 {
		t.Fatal(v)
	}
	dst := new(gaussianprocess.Classifier)
	roundTrip(t, m, dst)
	s2, err := dst.PredictProba(q)
	check(t, err)
	near(t, s, s2, 1e-14)
	o.MaxIterations = 1
	o.Tolerance = 1e-15
	m, err = gaussianprocess.FitClassification(ctx, x, y, o)
	if m == nil || !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(m, err)
	}
}
func TestPhase10HMM(t *testing.T) {
	ctx := context.Background()
	pi := []float64{.6, .4}
	a := matrix(t, 2, 2, []float64{.7, .3, .4, .6})
	b := matrix(t, 2, 3, []float64{.5, .4, .1, .1, .3, .6})
	m, err := sequence.NewHMM(pi, a, b)
	check(t, err)
	obs := []int{0, 1, 2}
	total, best := 0., 0.
	var path []int
	gamma := make([]float64, 6)
	pairs := make([]float64, 8)
	for mask := 0; mask < 8; mask++ {
		z := []int{mask / 4, mask / 2 % 2, mask % 2}
		v := pi[z[0]] * b.At(z[0], obs[0])
		for i := 1; i < 3; i++ {
			v *= a.At(z[i-1], z[i]) * b.At(z[i], obs[i])
		}
		total += v
		if v > best {
			best, path = v, z
		}
		for i, s := range z {
			gamma[i*2+s] += v
			if i < 2 {
				pairs[i*4+s*2+z[i+1]] += v
			}
		}
	}
	for i := range gamma {
		gamma[i] /= total
	}
	for i := range pairs {
		pairs[i] /= total
	}
	posterior, err := m.ForwardBackward(ctx, obs)
	check(t, err)
	near(t, []float64{posterior.LogLikelihood}, []float64{math.Log(total)}, 1e-14)
	near(t, posterior.States.Data(), gamma, 1e-14)
	for i, p := range posterior.Transitions {
		near(t, p.Data(), pairs[i*4:i*4+4], 1e-14)
	}
	p, ll, err := m.Viterbi(ctx, obs)
	check(t, err)
	wantLabels(t, p, path)
	near(t, []float64{ll}, []float64{math.Log(best)}, 1e-14)
	f, err := m.Filter(ctx, obs)
	check(t, err)
	probabilities(t, f)
	near(t, f.Row(2), posterior.States.Row(2), 1e-14)
	ll, err = m.LogLikelihood(ctx, obs)
	check(t, err)
	near(t, []float64{ll}, []float64{math.Log(total)}, 1e-14)
	dst := new(sequence.HMM)
	roundTrip(t, m, dst)
	p, _, err = dst.Viterbi(ctx, obs)
	check(t, err)
	wantLabels(t, p, path)
	deterministic, err := sequence.NewHMM([]float64{1}, matrix(t, 1, 1, []float64{1}), matrix(t, 1, 2, []float64{1, 0}))
	check(t, err)
	ll, err = deterministic.LogLikelihood(ctx, []int{1})
	check(t, err)
	if !math.IsInf(ll, -1) {
		t.Fatal(ll)
	}
	_, err = deterministic.ForwardBackward(ctx, []int{1})
	wantError(t, err, sequence.ErrImpossibleSequence)
	_, _, err = deterministic.Viterbi(ctx, []int{1})
	wantError(t, err, sequence.ErrImpossibleSequence)
}
func TestPhase10BaumWelch(t *testing.T) {
	ctx := context.Background()
	initial, err := sequence.NewHMM([]float64{.5, .5}, matrix(t, 2, 2, []float64{.6, .4, .4, .6}), matrix(t, 2, 2, []float64{.6, .4, .4, .6}))
	check(t, err)
	data := [][]int{{0, 0, 0, 0, 1, 1, 1, 1}, {0, 0, 0, 1, 1, 1}, {1, 1, 1, 1, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0}, {0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}}
	ll := func(m *sequence.HMM) float64 {
		v := 0.
		for _, x := range data {
			q, err := m.LogLikelihood(ctx, x)
			check(t, err)
			v += q
		}
		return v
	}
	before := ll(initial)
	m, err := sequence.FitBaumWelch(ctx, initial, data, sequence.BaumWelchOptions{MaxIterations: 200, Tolerance: 1e-8})
	if err != nil && !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(err)
	}
	after := ll(m)
	if after <= before+4 || ll(initial) != before || math.Abs(m.Stats().LogLikelihood-after) > 1e-10 {
		t.Fatal(before, after, m.Stats())
	}
	probabilities(t, m.Transitions())
	probabilities(t, m.Emissions())
	roundTrip(t, m, new(sequence.HMM))
	o := sequence.HMMOptions{States: 2, Symbols: 2, Restarts: 2, Seed: 42, BaumWelchOptions: sequence.BaumWelchOptions{MaxIterations: 100, Tolerance: 1e-5, Pseudocount: 1e-4}}
	a, err := sequence.FitHMM(ctx, data, o)
	if err != nil && !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(err)
	}
	b, err := sequence.FitHMM(ctx, data, o)
	if err != nil && !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(err)
	}
	near(t, a.Emissions().Data(), b.Emissions().Data(), 0)
	near(t, a.Transitions().Data(), b.Transitions().Data(), 0)
}
func TestPhase10CRF(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 3, 1, []float64{-1, 0, 2})
	w := matrix(t, 2, 1, []float64{-.4, .7})
	tr := matrix(t, 2, 2, []float64{.2, -.3, .4, .1})
	bias, start, end := []float64{.1, -.2}, []float64{.3, -.4}, []float64{-.2, .5}
	m, err := sequence.NewCRF(sequence.CRFParameters{Classes: []int{-5, 7}, Weights: w, Transitions: tr, Bias: bias, Start: start, End: end})
	check(t, err)
	total, best := 0., math.Inf(-1)
	var bestPath []int
	probs := make([]float64, 6)
	for mask := 0; mask < 8; mask++ {
		s := []int{mask / 4, mask / 2 % 2, mask % 2}
		score := start[s[0]] + end[s[2]]
		for i, j := range s {
			score += w.At(j, 0)*x.At(i, 0) + bias[j]
			if i > 0 {
				score += tr.At(s[i-1], j)
			}
		}
		v := math.Exp(score)
		total += v
		for i, j := range s {
			probs[2*i+j] += v
		}
		if score > best {
			best = score
			bestPath = []int{[]int{-5, 7}[s[0]], []int{-5, 7}[s[1]], []int{-5, 7}[s[2]]}
		}
	}
	for i := range probs {
		probs[i] /= total
	}
	z, err := m.LogPartition(ctx, x)
	check(t, err)
	near(t, []float64{z}, []float64{math.Log(total)}, 1e-13)
	p, err := m.PredictProba(x)
	check(t, err)
	near(t, p.Data(), probs, 1e-13)
	y, score, err := m.Viterbi(ctx, x)
	check(t, err)
	wantLabels(t, y, bestPath)
	near(t, []float64{score}, []float64{best}, 1e-13)
	ll, err := m.LogLikelihood(ctx, x, y)
	check(t, err)
	near(t, []float64{ll}, []float64{best - z}, 1e-13)
	data := []dense.Matrix[float64]{matrix(t, 4, 1, []float64{-2, -1, 1, 2}), matrix(t, 4, 1, []float64{2, 1, -1, -2}), matrix(t, 4, 1, []float64{-2, 2, -1, 1})}
	labels := [][]int{{-5, -5, 7, 7}, {7, 7, -5, -5}, {-5, 7, -5, 7}}
	fitted, err := sequence.FitCRF(ctx, data, labels, sequence.CRFOptions{MaxIterations: 400, L2: .03})
	check(t, err)
	for i, q := range data {
		y, err := fitted.Predict(q)
		check(t, err)
		wantLabels(t, y, labels[i])
		p, err := fitted.PredictProba(q)
		check(t, err)
		probabilities(t, p)
	}
	dst := new(sequence.CRF)
	roundTrip(t, fitted, dst)
	p, err = fitted.PredictProba(x)
	check(t, err)
	p2, err := dst.PredictProba(x)
	check(t, err)
	near(t, p.Data(), p2.Data(), 0)
}
func TestPhase10BayesianRegression(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 2, 1, []float64{1, 2})
	y := []float64{2, 4}
	m, err := bayes.FitBayesianRegression(ctx, x, y, bayes.BayesianLinearOptions{NoIntercept: true})
	check(t, err)
	near(t, m.Coefficients(), []float64{10. / 6}, 1e-14)
	cov, err := m.PosteriorCovariance(ctx)
	check(t, err)
	near(t, cov.Data(), []float64{1. / 6}, 1e-14)
	q := matrix(t, 1, 1, []float64{3})
	mu, v, err := m.PredictDistribution(q, false)
	check(t, err)
	near(t, mu, []float64{5}, 1e-14)
	near(t, v, []float64{1.5}, 1e-14)
	_, v, err = m.PredictDistribution(q, true)
	check(t, err)
	near(t, v, []float64{2.5}, 1e-14)
	near(t, []float64{m.LogEvidence()}, []float64{-.5 * (2*math.Log(2*math.Pi) + math.Log(6) + 20 - 100./6)}, 1e-13)
	dst := new(bayes.BayesianRegressor)
	roundTrip(t, m, dst)
	v, err = dst.Predict(q)
	check(t, err)
	near(t, v, mu, 0)
}
func TestPhase10VariationalRegression(t *testing.T) {
	ctx := context.Background()
	xv, y := make([]float64, 100), make([]float64, 100)
	for i := range y {
		xv[i] = float64(i%20)/10 - 1
		y[i] = 1 + 2*xv[i] + .15*float64(i%5-2)
	}
	x := matrix(t, len(y), 1, xv)
	o := bayes.VariationalOptions{PriorPrecision: 1, NoiseShape: 2, NoiseRate: .1, MaxIterations: 200, Tolerance: 1e-9}
	m, err := bayes.FitVariationalRegression(ctx, x, y, o)
	check(t, err)
	if math.Abs(m.Coefficients()[0]-2) > .12 || math.Abs(m.Intercept()-1) > .05 {
		t.Fatal(m.Coefficients(), m.Intercept())
	}
	shape, rate := m.NoisePosterior()
	near(t, []float64{shape}, []float64{52}, 0)
	if rate <= 0 || !m.Stats().Converged {
		t.Fatal(shape, rate, m.Stats())
	}
	q := matrix(t, 2, 1, []float64{0, 1})
	mu, v, err := m.PredictDistribution(q, false)
	check(t, err)
	_, obs, err := m.PredictDistribution(q, true)
	check(t, err)
	for i, z := range obs {
		near(t, []float64{z - v[i]}, []float64{rate / (shape - 1)}, 1e-14)
	}
	dst := new(bayes.VariationalRegressor)
	roundTrip(t, m, dst)
	p, err := dst.Predict(q)
	check(t, err)
	near(t, p, mu, 0)
	o.MaxIterations = 1
	a, err := bayes.FitVariationalRegression(ctx, x, y, o)
	if a == nil || !errors.Is(err, learning.ErrNoConvergence) {
		t.Fatal(a, err)
	}
	if a.Stats().ELBO >= m.Stats().ELBO {
		t.Fatal(a.Stats(), m.Stats())
	}
}
func TestPhase10StateSpace(t *testing.T) {
	ctx := context.Background()
	one := matrix(t, 1, 1, []float64{1})
	zero := matrix(t, 1, 1, []float64{0})
	opts := sequence.StateSpaceOptions{Transition: one, Observation: one, ProcessCovariance: zero, ObservationCovariance: one, InitialCovariance: one, InitialMean: []float64{0}}
	m, err := sequence.NewStateSpace(opts)
	check(t, err)
	x := matrix(t, 3, 1, []float64{1, 2, 3})
	f, err := m.Filter(ctx, x)
	check(t, err)
	near(t, f.FilteredMeans.Data(), []float64{.5, 1, 1.5}, 1e-13)
	near(t, f.PredictedMeans.Data(), []float64{0, .5, 1}, 1e-13)
	for i, v := range f.FilteredCovariances {
		near(t, v.Data(), []float64{1 / float64(i+2)}, 1e-13)
	}
	wantLL := 0.
	for i, innovation := range []float64{1, 1.5, 2} {
		s := 1 + 1/float64(i+1)
		wantLL -= .5 * (math.Log(2*math.Pi*s) + innovation*innovation/s)
	}
	near(t, []float64{f.LogLikelihood}, []float64{wantLL}, 1e-13)
	s, err := m.Smooth(ctx, x)
	check(t, err)
	near(t, s.Means.Data(), []float64{1.5, 1.5, 1.5}, 1e-13)
	for _, v := range s.Covariances {
		near(t, v.Data(), []float64{.25}, 1e-13)
	}
	prior := m.InitialState()
	for i := 0; i < x.Rows(); i++ {
		state, _, err := m.UpdateState(ctx, prior, x.Row(i))
		check(t, err)
		near(t, state.Mean, f.FilteredMeans.Row(i), 1e-13)
		prior, err = m.PredictState(ctx, state)
		check(t, err)
	}
	dst := new(sequence.StateSpace)
	roundTrip(t, m, dst)
	fp, err := dst.Filter(ctx, x)
	check(t, err)
	near(t, fp.FilteredMeans.Data(), f.FilteredMeans.Data(), 0)
	// Two-dimensional constant velocity with rank-one process covariance.
	m, err = sequence.NewStateSpace(sequence.StateSpaceOptions{
		Transition: matrix(t, 2, 2, []float64{1, 1, 0, 1}), Observation: matrix(t, 1, 2, []float64{1, 0}),
		ProcessCovariance: matrix(t, 2, 2, []float64{.01, .02, .02, .04}), ObservationCovariance: one,
		InitialCovariance: matrix(t, 2, 2, []float64{1, 0, 0, 1}), InitialMean: []float64{0, 0},
	})
	check(t, err)
	smooth, err := m.Smooth(ctx, matrix(t, 5, 1, []float64{0, 1, 2, 3, 4}))
	check(t, err)
	for i, p := range smooth.Covariances {
		for j := 0; j < 2; j++ {
			if p.At(j, j) < 0 || p.At(j, j) > smooth.Filter.FilteredCovariances[i].At(j, j)+1e-10 {
				t.Fatal(i, p.Data())
			}
		}
	}
	opts.ProcessCovariance = matrix(t, 1, 1, []float64{-1})
	_, err = sequence.NewStateSpace(opts)
	wantError(t, err, learning.ErrInvalidOption)
}
func TestPhase10Validation(t *testing.T) {
	ctx := context.Background()
	x := matrix(t, 1, 1, []float64{1})
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err := gaussianprocess.FitRegression(cancelled, x, []float64{1}, gaussianprocess.RegressionOptions{})
	wantError(t, err, context.Canceled)
	_, err = gaussianprocess.FitClassification(cancelled, x, []int{1}, gaussianprocess.ClassificationOptions{})
	wantError(t, err, context.Canceled)
	_, err = bayes.FitBayesianRegression(cancelled, x, []float64{1}, bayes.BayesianLinearOptions{})
	wantError(t, err, context.Canceled)
	_, err = bayes.FitVariationalRegression(cancelled, x, []float64{1}, bayes.VariationalOptions{})
	wantError(t, err, context.Canceled)
	_, err = sequence.FitHMM(cancelled, [][]int{{0}}, sequence.HMMOptions{States: 1, Symbols: 1})
	wantError(t, err, context.Canceled)
	_, err = sequence.FitCRF(cancelled, []dense.Matrix[float64]{x}, [][]int{{0}}, sequence.CRFOptions{})
	wantError(t, err, context.Canceled)
	a, err := gaussianprocess.FitRegression(ctx, x, []float64{1}, gaussianprocess.RegressionOptions{})
	check(t, err)
	b, err := bayes.FitBayesianRegression(ctx, x, []float64{1}, bayes.BayesianLinearOptions{})
	check(t, err)
	h, err := sequence.NewHMM([]float64{1}, x, x)
	check(t, err)
	for _, tc := range []struct {
		m      binaryModel
		change func(map[string]any)
	}{
		{a, func(s map[string]any) { s["Options"].(map[string]any)["NoiseVariance"] = -1 }},
		{b, func(s map[string]any) {
			s["Posterior"].(map[string]any)["Precision"].(map[string]any)["Values"].([]any)[0] = -1
		}},
		{h, func(s map[string]any) { s["Initial"].([]any)[0] = 2 }},
	} {
		before, err := tc.m.MarshalBinary()
		check(t, err)
		var state map[string]any
		check(t, json.Unmarshal(before, &state))
		tc.change(state["State"].(map[string]any))
		bad, err := json.Marshal(state)
		check(t, err)
		if err := tc.m.UnmarshalBinary(bad); err == nil {
			t.Fatalf("%T accepted corrupt model", tc.m)
		}
		after, err := tc.m.MarshalBinary()
		check(t, err)
		if !bytes.Equal(before, after) {
			t.Fatalf("%T changed on restore failure", tc.m)
		}
	}
}

func TestPhase10LogSpaceLongSequence(t *testing.T) {
	ctx := context.Background()
	// P(observation)=0.01; ordinary probability multiplication underflows.
	m, err := sequence.NewHMM([]float64{1}, matrix(t, 1, 1, []float64{1}), matrix(t, 1, 2, []float64{.01, .99}))
	check(t, err)
	obs := make([]int, 2000)
	l, err := m.LogLikelihood(ctx, obs)
	check(t, err)
	near(t, []float64{l}, []float64{2000 * math.Log(.01)}, 1e-8)
	post, err := m.ForwardBackward(ctx, obs)
	check(t, err)
	for _, v := range post.States.Data() {
		if v != 1 {
			t.Fatal(v)
		}
	}
	// Although exp(-800) alone underflows, covariance with large signal
	// variance is still representable.
	k := gaussianprocess.Kernel{Variance: 1e300}
	v, err := k.Evaluate([]float64{0}, []float64{40})
	check(t, err)
	near(t, []float64{math.Log(v)}, []float64{math.Log(1e300) - 800}, 1e-12)
}
