package linear

import (
	"context"
	"math"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/internal/rowset"
	"go-toolkit/ds/matrix/dense"
	"go-toolkit/ds/matrix/sparse/csr"
)

type PAVariant uint8

const (
	PAI PAVariant = iota
	PAII
)

// PassiveAggressiveOptions chooses the PA-I cap or PA-II quadratic penalty.
// C=0 defaults to 1. Epsilon is the regression insensitive-loss width.
// If enabled, the intercept is an extra constant feature in the PA norm.
type PassiveAggressiveOptions struct {
	C, Epsilon  float64
	Variant     PAVariant
	NoIntercept bool
}

func paOptions(o PassiveAggressiveOptions) (PassiveAggressiveOptions, error) {
	if o.C == 0 {
		o.C = 1
	}
	if !check.Finite(o.C) || o.C <= 0 || !check.Finite(o.Epsilon) || o.Epsilon < 0 || o.Variant > PAII {
		return o, learning.ErrInvalidOption
	}
	return o, nil
}
func (w *onlineWeights) pa(ctx context.Context, x rowset.Rows, y []float64, o PassiveAggressiveOptions, classifier bool) error {
	if err := w.validateBatch(ctx, x, y); err != nil {
		return err
	}
	next := w.clone()
	for i, v := range y {
		if err := ctx.Err(); err != nil {
			return err
		}
		score := x.Dot(i, next.coef, 1, next.bias)
		if !check.Finite(score) {
			return learning.ErrNonFinite
		}
		loss, sign := 0., 1.
		if classifier {
			sign = 2*v - 1
			loss = max(0, 1-sign*score)
		} else {
			delta := v - score
			loss = max(0, math.Abs(delta)-o.Epsilon)
			if delta < 0 {
				sign = -1
			}
		}
		if !check.Finite(loss) {
			return learning.ErrNonFinite
		}
		if loss > 0 {
			norm := x.Norm(i)
			if !o.NoIntercept {
				norm = math.Hypot(norm, 1)
			}
			denom := norm * norm
			if !check.Finite(denom) {
				return learning.ErrNonFinite
			}
			if denom > 0 {
				tau := 0.
				if o.Variant == PAI {
					tau = min(o.C, loss/denom)
				} else {
					tau = loss / (denom + .5/o.C)
				}
				if err := next.add(x, i, tau*sign, !o.NoIntercept); err != nil {
					return err
				}
			}
		}
		next.steps++
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	*w = next
	return nil
}

// PassiveAggressiveClassifier implements online binary margin classification
// (labels 0 and 1); a correctly classified point outside the margin is passive.
type PassiveAggressiveClassifier struct {
	onlineWeights
	opts PassiveAggressiveOptions
}

func NewPassiveAggressiveClassifier(features int, o PassiveAggressiveOptions) (*PassiveAggressiveClassifier, error) {
	o, err := paOptions(o)
	if err != nil || o.Epsilon != 0 {
		return nil, learning.ErrInvalidOption
	}
	w, err := newWeights(features)
	if err != nil {
		return nil, err
	}
	return &PassiveAggressiveClassifier{w, o}, nil
}
func (m *PassiveAggressiveClassifier) partial(ctx context.Context, x rowset.Rows, y []int) error {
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
	return m.pa(ctx, x, v, m.opts, true)
}
func (m *PassiveAggressiveClassifier) PartialFit(ctx context.Context, x dense.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Dense(x), y)
}
func (m *PassiveAggressiveClassifier) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64], y []int) error {
	return m.partial(ctx, rowset.Sparse(x), y)
}
func (m *PassiveAggressiveClassifier) Predict(x dense.Matrix[float64]) ([]int, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.predictClasses(rowset.Dense(x))
}
func (m *PassiveAggressiveClassifier) PredictSparse(x *csr.Matrix[float64]) ([]int, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.predictClasses(rowset.Sparse(x))
}
func (m *PassiveAggressiveClassifier) DecisionFunction(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Dense(x))
}
func (m *PassiveAggressiveClassifier) DecisionFunctionSparse(x *csr.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Sparse(x))
}

// PassiveAggressiveRegressor implements epsilon-insensitive online regression.
type PassiveAggressiveRegressor struct {
	onlineWeights
	opts PassiveAggressiveOptions
}

func NewPassiveAggressiveRegressor(features int, o PassiveAggressiveOptions) (*PassiveAggressiveRegressor, error) {
	o, err := paOptions(o)
	if err != nil {
		return nil, err
	}
	w, err := newWeights(features)
	if err != nil {
		return nil, err
	}
	return &PassiveAggressiveRegressor{w, o}, nil
}
func (m *PassiveAggressiveRegressor) partial(ctx context.Context, x rowset.Rows, y []float64) error {
	if m == nil || len(m.coef) == 0 {
		return learning.ErrNotFitted
	}
	return m.pa(ctx, x, y, m.opts, false)
}
func (m *PassiveAggressiveRegressor) PartialFit(ctx context.Context, x dense.Matrix[float64], y []float64) error {
	return m.partial(ctx, rowset.Dense(x), y)
}
func (m *PassiveAggressiveRegressor) PartialFitSparse(ctx context.Context, x *csr.Matrix[float64], y []float64) error {
	return m.partial(ctx, rowset.Sparse(x), y)
}
func (m *PassiveAggressiveRegressor) Predict(x dense.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Dense(x))
}
func (m *PassiveAggressiveRegressor) PredictSparse(x *csr.Matrix[float64]) ([]float64, error) {
	if m == nil {
		return nil, learning.ErrNotFitted
	}
	return m.scores(rowset.Sparse(x))
}

type paState struct {
	Coefficients []float64
	Bias         float64
	Steps        uint64
	Options      PassiveAggressiveOptions
}

func (w *onlineWeights) paWire(o PassiveAggressiveOptions) paState {
	return paState{w.coef, w.bias, w.steps, o}
}
func restorePA(b []byte, kind string, classifier bool) (onlineWeights, PassiveAggressiveOptions, error) {
	var s paState
	if err := modelio.Decode(b, kind, &s); err != nil {
		return onlineWeights{}, PassiveAggressiveOptions{}, err
	}
	o, err := paOptions(s.Options)
	if err != nil || o != s.Options || classifier && o.Epsilon != 0 {
		return onlineWeights{}, o, learning.ErrInvalidOption
	}
	w, err := restoreWeights(s.Coefficients, s.Bias, 1, s.Steps, o.NoIntercept)
	return w, o, err
}
func (m *PassiveAggressiveClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.pa-classifier", m.paWire(m.opts))
}
func (m *PassiveAggressiveClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	w, o, err := restorePA(b, "linear.pa-classifier", true)
	if err != nil {
		return err
	}
	*m = PassiveAggressiveClassifier{w, o}
	return nil
}
func (m *PassiveAggressiveRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.pa-regressor", m.paWire(m.opts))
}
func (m *PassiveAggressiveRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	w, o, err := restorePA(b, "linear.pa-regressor", false)
	if err != nil {
		return err
	}
	*m = PassiveAggressiveRegressor{w, o}
	return nil
}
