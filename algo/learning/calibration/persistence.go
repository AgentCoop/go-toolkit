package calibration

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"slices"
)

type plattState struct{ Scale, A, B float64 }

func (m *Platt) MarshalBinary() ([]byte, error) {
	if m == nil || m.scale == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("calibration.platt", plattState{m.scale, m.a, m.b})
}
func (m *Platt) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s plattState
	if err := modelio.Decode(b, "calibration.platt", &s); err != nil {
		return err
	}
	if !(s.Scale > 0) || !check.Finite(s.Scale) || !check.Finite(s.A) || !check.Finite(s.B) {
		return learning.ErrInvalidOption
	}
	*m = Platt{s.Scale, s.A, s.B}
	return nil
}

type isotonicState struct{ X, Y []float64 }

func (m *Isotonic) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.x) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("calibration.isotonic", isotonicState{m.x, m.y})
}
func (m *Isotonic) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s isotonicState
	if err := modelio.Decode(b, "calibration.isotonic", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.X, len(s.X)) || !modelio.Vector(s.Y, len(s.X)) || !slices.IsSorted(s.Y) {
		return learning.ErrInvalidOption
	}
	for i, x := range s.X {
		if i > 0 && x <= s.X[i-1] || s.Y[i] < 0 || s.Y[i] > 1 {
			return learning.ErrInvalidOption
		}
	}
	*m = Isotonic{s.X, s.Y}
	return nil
}
