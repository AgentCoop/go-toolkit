package linear

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
)

type regressionState struct {
	Coefficients []float64
	Intercept    float64
	Rank         int
}

func (m *Regression) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.regression", regressionState{m.coef, m.intercept, m.rank})
}
func (m *Regression) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s regressionState
	if err := modelio.Decode(b, "linear.regression", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Coefficients, len(s.Coefficients)) || !check.Finite(s.Intercept) || s.Rank < 0 || s.Rank > len(s.Coefficients) {
		return learning.ErrInvalidOption
	}
	*m = Regression{s.Coefficients, s.Intercept, s.Rank}
	return nil
}

type logisticState struct {
	Coefficients []float64
	Intercept    float64
	Stats        LogisticStats
}

func (m *Logistic) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.coef) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("linear.logistic", logisticState{m.coef, m.intercept, m.stats})
}
func (m *Logistic) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s logisticState
	if err := modelio.Decode(b, "linear.logistic", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Coefficients, len(s.Coefficients)) || !check.Finite(s.Intercept) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.GradientNorm) || s.Stats.GradientNorm < 0 {
		return learning.ErrInvalidOption
	}
	*m = Logistic{s.Coefficients, s.Intercept, s.Stats}
	return nil
}
