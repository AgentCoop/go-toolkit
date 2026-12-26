package selection

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

type varianceState struct {
	Features  int
	Indices   []int
	Variances []float64
}

func (m *VarianceThreshold) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.indices) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("feature.variance_threshold", varianceState{m.features, m.indices, m.variances})
}
func (m *VarianceThreshold) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s varianceState
	if err := modelio.Decode(b, "feature.variance_threshold", &s); err != nil {
		return err
	}
	if len(s.Indices) == 0 || !modelio.Vector(s.Variances, s.Features) {
		return learning.ErrDimension
	}
	prev := -1
	for _, i := range s.Indices {
		if i <= prev || i >= s.Features {
			return learning.ErrDimension
		}
		prev = i
	}
	for _, v := range s.Variances {
		if v < 0 {
			return learning.ErrInvalidOption
		}
	}
	*m = VarianceThreshold{s.Features, s.Indices, s.Variances}
	return nil
}
