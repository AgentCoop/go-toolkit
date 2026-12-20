package preprocessing

import (
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/ds/matrix/dense"
)

// LabelEncoder maps strings to contiguous zero-based indices in sorted
// lexical class order. Unseen labels produce ErrInvalidLabel.
type LabelEncoder struct {
	classes []string
	indices map[string]int
}

func FitLabelEncoder(labels []string) (*LabelEncoder, error) {
	if len(labels) == 0 {
		return nil, learning.ErrDimension
	}
	classes := slices.Clone(labels)
	slices.Sort(classes)
	classes = slices.Compact(classes)
	indices := make(map[string]int, len(classes))
	for i, s := range classes {
		indices[s] = i
	}
	return &LabelEncoder{classes, indices}, nil
}
func (e *LabelEncoder) Classes() []string {
	if e == nil {
		return nil
	}
	return slices.Clone(e.classes)
}
func (e *LabelEncoder) Transform(labels []string) ([]int, error) {
	if e == nil || len(e.classes) == 0 {
		return nil, learning.ErrNotFitted
	}
	out := make([]int, len(labels))
	for i, s := range labels {
		v, ok := e.indices[s]
		if !ok {
			return nil, learning.ErrInvalidLabel
		}
		out[i] = v
	}
	return out, nil
}
func (e *LabelEncoder) InverseTransform(codes []int) ([]string, error) {
	if e == nil || len(e.classes) == 0 {
		return nil, learning.ErrNotFitted
	}
	out := make([]string, len(codes))
	for i, c := range codes {
		if c < 0 || c >= len(e.classes) {
			return nil, learning.ErrInvalidLabel
		}
		out[i] = e.classes[c]
	}
	return out, nil
}

// OneHot returns one indicator column per fitted class.
func (e *LabelEncoder) OneHot(labels []string) (dense.Matrix[float64], error) {
	codes, err := e.Transform(labels)
	if err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](len(codes), len(e.classes))
	if err != nil {
		return dense.Matrix[float64]{}, learning.ErrDimension
	}
	for i, c := range codes {
		out.Set(i, c, 1)
	}
	return out, nil
}
