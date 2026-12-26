package density

import (
	"context"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
)

type kdeState struct {
	X         modelio.Matrix
	Bandwidth float64
}

func (m *KDE) MarshalBinary() ([]byte, error) {
	if m == nil || !m.x.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("density.kde", kdeState{modelio.Pack(m.x), m.bandwidth})
}
func (m *KDE) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s kdeState
	if err := modelio.Decode(b, "density.kde", &s); err != nil {
		return err
	}
	x, err := s.X.Unpack()
	if err != nil {
		return err
	}
	v, err := FitKDE(context.Background(), x, KDEOptions{s.Bandwidth})
	if err != nil {
		return err
	}
	*m = *v
	return nil
}

type mixtureState struct {
	Means, Variances modelio.Matrix
	Weights          []float64
	Stats            MixtureStats
}

func (m *GaussianMixture) MarshalBinary() ([]byte, error) {
	if m == nil || !m.means.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("density.mixture", mixtureState{modelio.Pack(m.means), modelio.Pack(m.variances), m.weights, m.stats})
}
func (m *GaussianMixture) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s mixtureState
	if err := modelio.Decode(b, "density.mixture", &s); err != nil {
		return err
	}
	a, err := s.Means.Unpack()
	if err != nil {
		return err
	}
	v, err := s.Variances.Unpack()
	if err != nil {
		return err
	}
	if a.Rows() != v.Rows() || a.Cols() != v.Cols() || !modelio.Positive(v.Data(), len(v.Data())) || !modelio.Probabilities(s.Weights, a.Rows()) || s.Stats.Iterations < 0 || !check.Finite(s.Stats.MeanLogLikelihood) {
		return learning.ErrInvalidOption
	}
	*m = GaussianMixture{a, v, s.Weights, s.Stats}
	return nil
}
