package bayes

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

type classifierState struct {
	Kind          kind
	Classes       []int
	Prior         []float64
	First, Second modelio.Matrix
}

func (m *Classifier) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("bayes.classifier", classifierState{m.kind, m.classes, m.prior, modelio.Pack(m.first), modelio.Pack(m.second)})
}
func (m *Classifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s classifierState
	if err := modelio.Decode(b, "bayes.classifier", &s); err != nil {
		return err
	}
	a, err := s.First.Unpack()
	if err != nil {
		return err
	}
	v, err := s.Second.Unpack()
	if err != nil {
		return err
	}
	n := len(s.Classes)
	if s.Kind > bernoulli || !modelio.Classes(s.Classes) || !modelio.Vector(s.Prior, n) || a.Rows() != n || v.Rows() != n || a.Cols() != v.Cols() {
		return learning.ErrInvalidOption
	}
	for _, p := range s.Prior {
		if p > 0 {
			return learning.ErrInvalidOption
		}
	}
	if s.Kind == gaussian {
		if !modelio.Positive(v.Data(), len(v.Data())) {
			return learning.ErrInvalidOption
		}
	} else {
		for _, p := range a.Data() {
			if p > 0 {
				return learning.ErrInvalidOption
			}
		}
		for _, p := range v.Data() {
			if p > 0 {
				return learning.ErrInvalidOption
			}
		}
	}
	*m = Classifier{s.Kind, a.Cols(), s.Classes, s.Prior, a, v}
	return nil
}
