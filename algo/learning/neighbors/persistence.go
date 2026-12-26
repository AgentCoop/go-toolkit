package neighbors

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

type indexState struct {
	X      modelio.Matrix
	Metric Metric
}

func (m *Index) MarshalBinary() ([]byte, error) {
	if m == nil || !m.x.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("neighbors.index", indexState{modelio.Pack(m.x), m.metric})
}
func (m *Index) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s indexState
	if err := modelio.Decode(b, "neighbors.index", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	v, err := FitIndex(context.Background(), x, s.Metric)
	if err != nil {
		return err
	}
	*m = *v
	return nil
}

type classifierState struct {
	X       modelio.Matrix
	Labels  []int
	Options Options
}

func (m *Classifier) MarshalBinary() ([]byte, error) {
	if m == nil || m.index == nil {
		return nil, learning.ErrNotFitted
	}
	y := make([]int, len(m.labels))
	for i, c := range m.labels {
		y[i] = m.classes[c]
	}
	return modelio.Encode("neighbors.classifier", classifierState{modelio.Pack(m.index.x), y, m.opts})
}
func (m *Classifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s classifierState
	if err := modelio.Decode(b, "neighbors.classifier", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	v, err := FitClassifier(context.Background(), x, s.Labels, s.Options)
	if err != nil {
		return err
	}
	*m = *v
	return nil
}

type regressorState struct {
	X       modelio.Matrix
	Targets []float64
	Options Options
}

func (m *Regressor) MarshalBinary() ([]byte, error) {
	if m == nil || m.index == nil {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("neighbors.regressor", regressorState{modelio.Pack(m.index.x), m.y, m.opts})
}
func (m *Regressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s regressorState
	if err := modelio.Decode(b, "neighbors.regressor", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	v, err := FitRegressor(context.Background(), x, s.Targets, s.Options)
	if err != nil {
		return err
	}
	*m = *v
	return nil
}
