package linear

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/internal/rowset"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

// OnlineOptions controls per-observation SGD. Step t uses
// LearningRate/sqrt(1+Decay*t). L2 regularizes coefficients but not intercept.
// LearningRate=0 selects .01. Zero Decay gives a constant step.
type OnlineOptions struct {
	LearningRate, Decay, L2 float64
	NoIntercept             bool
}
type onlineWeights struct {
	coef        []float64
	bias, scale float64
	steps       uint64
}

func (w *onlineWeights) clone() onlineWeights {
	return onlineWeights{slices.Clone(w.coef), w.bias, w.scale, w.steps}
}
func (w *onlineWeights) Coefficients() []float64 {
	out := slices.Clone(w.coef)
	for i := range out {
		out[i] *= w.scale
	}
	return out
}
func (w *onlineWeights) Intercept() float64  { return w.bias }
func (w *onlineWeights) SamplesSeen() uint64 { return w.steps }
func newWeights(features int) (onlineWeights, error) {
	if features < 1 || features > math.MaxInt/8 {
		return onlineWeights{}, learning.ErrDimension
	}
	return onlineWeights{coef: make([]float64, features), scale: 1}, nil
}
func onlineOptions(o OnlineOptions) (OnlineOptions, error) {
	if o.LearningRate == 0 {
		o.LearningRate = .01
	}
	if !check.Finite(o.LearningRate) || o.LearningRate <= 0 || !check.Finite(o.Decay) || o.Decay < 0 || !check.Finite(o.L2) || o.L2 < 0 || o.LearningRate*o.L2 > 1 {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}
func binaryTargets(y []int, n int) ([]float64, error) {
	if len(y) != n {
		return nil, learning.ErrDimension
	}
	v := make([]float64, n)
	for i, a := range y {
		if a != 0 && a != 1 {
			return nil, learning.ErrInvalidLabel
		}
		v[i] = float64(a)
	}
	return v, nil
}
func (w *onlineWeights) scores(x rowset.Rows) ([]float64, error) {
	if w.steps == 0 {
		return nil, learning.ErrNotFitted
	}
	if err := x.Validate(context.Background(), len(w.coef)); err != nil {
		return nil, err
	}
	out := make([]float64, x.Rows())
	for i := range out {
		out[i] = x.Dot(i, w.coef, w.scale, w.bias)
	}
	if err := check.Values(out); err != nil {
		return nil, err
	}
	return out, nil
}
func (w *onlineWeights) predictClasses(x rowset.Rows) ([]int, error) {
	s, err := w.scores(x)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(s))
	for i, v := range s {
		if v >= 0 {
			out[i] = 1
		}
	}
	return out, nil
}
func (w *onlineWeights) validateBatch(ctx context.Context, x rowset.Rows, y []float64) error {
	if err := x.Validate(ctx, len(w.coef)); err != nil {
		return err
	}
	if len(y) != x.Rows() {
		return learning.ErrDimension
	}
	if err := check.Values(y); err != nil {
		return err
	}
	if uint64(x.Rows()) > math.MaxUint64-w.steps {
		return learning.ErrInvalidOption
	}
	return nil
}

// shrink implements exact lazy global L2 scaling. Sparse updates touch only
// nonzero coordinates except occasional O(P) renormalization and batch copy.
func (w *onlineWeights) shrink(factor float64) {
	if factor == 0 {
		clear(w.coef)
		w.scale = 1
		return
	}
	w.scale *= factor
	if w.scale < 1e-100 {
		for j := range w.coef {
			w.coef[j] *= w.scale
		}
		w.scale = 1
	}
}
func (w *onlineWeights) add(x rowset.Rows, i int, update float64, intercept bool) error {
	if !check.Finite(update) {
		return learning.ErrNonFinite
	}
	// Renormalize before a raw update that would overflow although actual
	// coefficients could remain finite.
	if math.Abs(update) > math.MaxFloat64*w.scale {
		w.shrink(1)
		for j := range w.coef {
			w.coef[j] *= w.scale
		}
		w.scale = 1
	}
	valid := true
	x.Each(i, func(j int, v float64) {
		a := math.FMA(update/w.scale, v, w.coef[j])
		if !check.Finite(a) || !check.Finite(a*w.scale) {
			valid = false
		}
		w.coef[j] = a
	})
	if intercept {
		w.bias += update
	}
	if !valid || !check.Finite(w.bias) {
		return learning.ErrNonFinite
	}
	return nil
}
func (w *onlineWeights) sgd(ctx context.Context, x rowset.Rows, y []float64, o OnlineOptions, logistic bool) error {
	if err := w.validateBatch(ctx, x, y); err != nil {
		return err
	}
	next := w.clone()
	for i, v := range y {
		if err := ctx.Err(); err != nil {
			return err
		}
		score := x.Dot(i, next.coef, next.scale, next.bias)
		if !check.Finite(score) {
			return learning.ErrNonFinite
		}
		if logistic {
			score = sigmoid(score)
		}
		step := o.LearningRate / math.Sqrt(1+o.Decay*float64(next.steps))
		if !check.Finite(step) || step <= 0 {
			return learning.ErrNonFinite
		}
		// Gradient evaluated at pre-shrink parameters.
		next.shrink(1 - step*o.L2)
		if err := next.add(x, i, step*(v-score), !o.NoIntercept); err != nil {
			return err
		}
		next.steps++
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	*w = next
	return nil
}

// OnlineRegressor implements incremental squared-loss linear regression.
// PartialFit is transactional; calls mutating the model need external
// synchronization with other updates and prediction.
type OnlineRegressor struct {
	onlineWeights
	opts OnlineOptions
}

func NewOnlineRegressor(features int, o OnlineOptions) (*OnlineRegressor, error) {
	o, err := onlineOptions(o)
	if err != nil {
		return nil, err
	}
	w, err := newWeights(features)
	if err != nil {
		return nil, err
	}
	return &OnlineRegressor{w, o}, nil
}
func (m *OnlineRegressor) PartialFit(ctx context.Context, x dense.Matrix[float64], y []float64) error {
	return m.partial(ctx, rowset.Dense(x), y)
}
func (m *OnlineRegressor) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64], y []float64) error {
	return m.partial(ctx, rowset.Sparse(x), y)
}
func (m *OnlineRegressor) partial(ctx context.Context, x rowset.Rows, y []float64) error {
	if m == nil || len(m.coef) == 0 {
		return learning.ErrNotFitted
	}
	return m.sgd(ctx, x, y, m.opts, false)
}
func (m *OnlineRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Dense(x))
}
func (m *OnlineRegressor) PredictSparse(x *csr.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Sparse(x))
}

// OnlineLogistic uses binary cross-entropy SGD with stable sigmoid.
type OnlineLogistic struct {
	onlineWeights
	opts OnlineOptions
}

func NewOnlineLogistic(features int, o OnlineOptions) (*OnlineLogistic, error) {
	o, err := onlineOptions(o)
	if err != nil {
		return nil, err
	}
	w, err := newWeights(features)
	if err != nil {
		return nil, err
	}
	return &OnlineLogistic{w, o}, nil
}
func (m *OnlineLogistic) PartialFit(ctx context.Context, x dense.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Dense(x), y)
}
func (m *OnlineLogistic) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Sparse(x), y)
}
func (m *OnlineLogistic) partial(ctx context.Context, x rowset.Rows, y []int) error {
	if m == nil || len(m.coef) == 0 {
		return learning.ErrNotFitted
	}
	if err := check.Context(ctx); err != nil {
		return err
	}
	v, err := binaryTargets(y, x.Rows())
	if err != nil {
		return err
	}
	return m.sgd(ctx, x, v, m.opts, true)
}
func (m *OnlineLogistic) DecisionFunction(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Dense(x))
}
func (m *OnlineLogistic) DecisionFunctionSparse(x *csr.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Sparse(x))
}
func (m *OnlineLogistic) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.predictClasses(rowset.Dense(x))
}
func (m *OnlineLogistic) PredictSparse(x *csr.Matrix[float64]) ([]int, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.predictClasses(rowset.Sparse(x))
}
func (m *OnlineLogistic) probabilities(x rowset.Rows) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	s, err := m.scores(x)
	if err != nil {
		return nil, err
	}
	for i, v := range s {
		s[i] = sigmoid(v)
	}
	return s, nil
}
func (m *OnlineLogistic) PredictProba(x dense.Matrix[float64]) ([]float64, error) {
	return m.probabilities(rowset.Dense(x))
}
func (m *OnlineLogistic) PredictProbaSparse(x *csr.Matrix[float64]) ([]float64, error) {
	return m.probabilities(rowset.Sparse(x))
}

type onlineState struct {
	Coefficients []float64
	Bias, Scale  float64
	Steps        uint64
	Options      OnlineOptions
}

func (w *onlineWeights) wire(o OnlineOptions) onlineState {
	return onlineState{w.coef, w.bias, w.scale, w.steps, o}
}
func restoreWeights(coef []float64, bias, scale float64, steps uint64, noIntercept bool) (onlineWeights, error) {
	if !modelio.Vector(coef, len(coef)) || !check.Finite(bias) || !check.Finite(scale) || scale <= 0 || scale > 1 || noIntercept && bias != 0 {
		return onlineWeights{}, learning.ErrInvalidOption
	}
	if steps == 0 {
		if bias != 0 || scale != 1 {
			return onlineWeights{}, learning.ErrInvalidOption
		}
		for _, v := range coef {
			if v != 0 {
				return onlineWeights{}, learning.ErrInvalidOption
			}
		}
	}
	return onlineWeights{coef, bias, scale, steps}, nil
}
func restoreOnline(b []byte, kind string) (onlineWeights, OnlineOptions, error) {
	var s onlineState
	if err := modelio.Decode(b, kind, &s); err != nil {
		return onlineWeights{}, OnlineOptions{}, err
	}
	o, err := onlineOptions(s.Options)
	if err != nil || o != s.Options {
		return onlineWeights{}, o, learning.ErrInvalidOption
	}
	w, err := restoreWeights(s.Coefficients, s.Bias, s.Scale, s.Steps, o.NoIntercept)
	return w, o, err
}
func (m *OnlineRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.online-regressor", m.wire(m.opts))
}
func (m *OnlineRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	w, o, err := restoreOnline(b, "linear.online-regressor")
	if err != nil {
		return err
	}
	*m = OnlineRegressor{w, o}
	return nil
}
func (m *OnlineLogistic) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.online-logistic", m.wire(m.opts))
}
func (m *OnlineLogistic) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	w, o, err := restoreOnline(b, "linear.online-logistic")
	if err != nil {
		return err
	}
	*m = OnlineLogistic{w, o}
	return nil
}
