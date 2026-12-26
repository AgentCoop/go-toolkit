package text

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/modelio"
)

func (m *Vectorizer) MarshalBinary() ([]byte, error) {
	if m == nil || m.Len() == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("feature.text.vectorizer", m.Snapshot())
}
func (m *Vectorizer) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s Snapshot
	if err := modelio.Decode(b, "feature.text.vectorizer", &s); err != nil {
		return err
	}
	v, err := Restore(s)
	if err != nil {
		return err
	}
	*m = *v
	return nil
}
