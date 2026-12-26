package clustering

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
)

type kmeansState struct {
	Centers modelio.Matrix
	Offset  []float64
	Labels  []int
	Stats   KMeansStats
}

func (m *KMeans) MarshalBinary() ([]byte, error) {
	if m == nil || !m.centers.Valid() {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("clustering.kmeans", kmeansState{modelio.Pack(m.centers), m.offset, m.labels, m.stats})
}
func (m *KMeans) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s kmeansState
	if err := modelio.Decode(b, "clustering.kmeans", &s); err != nil {
		return err
	}
	c, err := s.Centers.Unpack()
	if err != nil {
		return err
	}
	if !modelio.Vector(s.Offset, c.Cols()) || len(s.Labels) < c.Rows() || s.Stats.Iterations < 0 || !check.Finite(s.Stats.Inertia) || s.Stats.Inertia < 0 {
		return learning.ErrInvalidOption
	}
	for _, l := range s.Labels {
		if l < 0 || l >= c.Rows() {
			return learning.ErrInvalidLabel
		}
	}
	*m = KMeans{c, s.Offset, s.Labels, s.Stats}
	return nil
}
