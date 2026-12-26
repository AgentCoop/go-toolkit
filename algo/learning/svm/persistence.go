package svm

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/ds/matrix/dense"
)

type classifierState struct {
	Features              int
	Classes               []int
	Options               Options
	Support               modelio.Matrix
	Coefficients, Weights []float64
	Bias                  float64
	Stats                 Stats
}

func (m *Classifier) MarshalBinary() ([]byte, error) {
	if m == nil || m.features == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("svm.classifier", classifierState{m.features, m.classes, m.options, modelio.Pack(m.support), m.coefficients, m.weights, m.bias, m.stats})
}
func (m *Classifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s classifierState
	if err := modelio.Decode(b, "svm.classifier", &s); err != nil {
		return err
	}
	if s.Features < 1 || len(s.Classes) != 2 || !modelio.Classes(s.Classes) || !check.Finite(s.Bias) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.KKTGap) || s.Stats.KKTGap < 0 || check.Values(s.Coefficients) != nil {
		return learning.ErrInvalidOption
	}
	o, err := options(s.Options, s.Features)
	if err != nil || o != s.Options {
		return learning.ErrInvalidOption
	}
	var v dense.Matrix[float64]
	if len(s.Coefficients) > 0 {
		v, err = s.Support.Unpack()
		if err != nil {
			return err
		}
		if v.Rows() != len(s.Coefficients) || v.Cols() != s.Features {
			return learning.ErrDimension
		}
	} else if s.Support.Rows != 0 || s.Support.Cols != 0 || len(s.Support.Values) != 0 {
		return learning.ErrDimension
	}
	if o.Kernel == Linear {
		if !modelio.Vector(s.Weights, s.Features) {
			return learning.ErrDimension
		}
	} else if len(s.Weights) != 0 {
		return learning.ErrDimension
	}
	*m = Classifier{s.Features, s.Classes, o, v, s.Coefficients, s.Weights, s.Bias, s.Stats}
	return nil
}
