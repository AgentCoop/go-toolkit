package decomposition

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

type pcaState struct {
	Mean            []float64
	Components      modelio.Matrix
	Variance, Ratio []float64
}

func (m *PCA) MarshalBinary() ([]byte, error) {
	if m == nil || !m.components.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("decomposition.pca", pcaState{m.mean, modelio.Pack(m.components), m.variance, m.ratio})
}
func (m *PCA) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s pcaState
	if err := modelio.Decode(b, "decomposition.pca", &s); err != nil {
		return err
	}
	c, err := s.Components.Unpack()
	if err != nil {
		return err
	}
	if c.Rows() > c.Cols() || !modelio.Vector(s.Mean, c.Cols()) || !modelio.Vector(s.Variance, c.Rows()) || !modelio.Vector(s.Ratio, c.Rows()) {
		return learning.ErrInvalidOption
	}
	for i, v := range s.Variance {
		if v < 0 || s.Ratio[i] < 0 || s.Ratio[i] > 1+1e-8 {
			return learning.ErrInvalidOption
		}
	}
	*m = PCA{s.Mean, c, s.Variance, s.Ratio}
	return nil
}
