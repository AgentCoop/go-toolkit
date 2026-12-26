package feature

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
	"slices"
)

type polynomialState struct {
	Features int
	Terms    [][]int
}

func (m *Polynomial) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.terms) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("feature.polynomial", polynomialState{m.features, m.terms})
}
func (m *Polynomial) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s polynomialState
	if err := modelio.Decode(b, "feature.polynomial", &s); err != nil {
		return err
	}
	if s.Features < 1 || len(s.Terms) < 1 || len(s.Terms) > 1000000 {
		return learning.ErrDimension
	}
	total := 0
	for i, t := range s.Terms {
		if len(t) > 10000 || len(t) > 10000000-total {
			return learning.ErrDimension
		}
		total += len(t)
		for j, k := range t {
			if k < 0 || k >= s.Features || (j > 0 && k < t[j-1]) {
				return learning.ErrInvalidOption
			}
		}
		if i > 0 {
			prev := s.Terms[i-1]
			if len(t) < len(prev) || (len(t) == len(prev) && slices.Compare(t, prev) <= 0) {
				return learning.ErrInvalidOption
			}
		}
	}
	*m = Polynomial{s.Features, s.Terms}
	return nil
}
