package preprocessing

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"slices"
)

type scalerState struct{ Offset, Scale []float64 }

func (m *StandardScaler) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.mean) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.StandardScaler", scalerState{m.mean, m.scale})
}
func (m *StandardScaler) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s scalerState
	if err := modelio.Decode(b, "preprocessing.StandardScaler", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Offset, len(s.Offset)) || !modelio.Positive(s.Scale, len(s.Offset)) {
		return learning.ErrInvalidOption
	}
	*m = StandardScaler{s.Offset, s.Scale}
	return nil
}
func (m *MinMaxScaler) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.minimum) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.MinMaxScaler", scalerState{m.minimum, m.span})
}
func (m *MinMaxScaler) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s scalerState
	if err := modelio.Decode(b, "preprocessing.MinMaxScaler", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Offset, len(s.Offset)) || !modelio.Positive(s.Scale, len(s.Offset)) {
		return learning.ErrInvalidOption
	}
	*m = MinMaxScaler{s.Offset, s.Scale}
	return nil
}
func (m *RobustScaler) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.center) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.RobustScaler", scalerState{m.center, m.scale})
}
func (m *RobustScaler) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s scalerState
	if err := modelio.Decode(b, "preprocessing.RobustScaler", &s); err != nil {
		return err
	}
	if !modelio.Vector(s.Offset, len(s.Offset)) || !modelio.Positive(s.Scale, len(s.Offset)) {
		return learning.ErrInvalidOption
	}
	*m = RobustScaler{s.Offset, s.Scale}
	return nil
}
func (m *MaxAbsScaler) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.scale) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.MaxAbsScaler", m.scale)
}
func (m *MaxAbsScaler) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s []float64
	if err := modelio.Decode(b, "preprocessing.MaxAbsScaler", &s); err != nil {
		return err
	}
	if !modelio.Positive(s, len(s)) {
		return learning.ErrInvalidOption
	}
	*m = MaxAbsScaler{s}
	return nil
}
func (m *MeanImputer) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.means) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.MeanImputer", m.means)
}
func (m *MeanImputer) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s []float64
	if err := modelio.Decode(b, "preprocessing.MeanImputer", &s); err != nil {
		return err
	}
	if !modelio.Vector(s, len(s)) {
		return learning.ErrInvalidOption
	}
	*m = MeanImputer{s}
	return nil
}
func (m *MedianImputer) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.medians) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.MedianImputer", m.medians)
}
func (m *MedianImputer) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s []float64
	if err := modelio.Decode(b, "preprocessing.MedianImputer", &s); err != nil {
		return err
	}
	if !modelio.Vector(s, len(s)) {
		return learning.ErrInvalidOption
	}
	*m = MedianImputer{s}
	return nil
}
func (m *LabelEncoder) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.classes) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.LabelEncoder", m.classes)
}
func (m *LabelEncoder) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s []string
	if err := modelio.Decode(b, "preprocessing.LabelEncoder", &s); err != nil {
		return err
	}
	v, err := FitLabelEncoder(s)
	if err != nil {
		return err
	}
	if !slices.Equal(s, v.classes) {
		return learning.ErrInvalidLabel
	}
	*m = *v
	return nil
}
func (m *QuantileTransformer) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.columns) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("preprocessing.QuantileTransformer", m.columns)
}
func (m *QuantileTransformer) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s [][]float64
	if err := modelio.Decode(b, "preprocessing.QuantileTransformer", &s); err != nil {
		return err
	}
	if len(s) == 0 {
		return learning.ErrDimension
	}
	n := len(s[0])
	for _, v := range s {
		if n == 0 || len(v) != n || !slices.IsSorted(v) || check.Values(v) != nil {
			return learning.ErrInvalidOption
		}
	}
	*m = QuantileTransformer{s}
	return nil
}
