package check

import (
	"slices"
	"sort"

	"go-toolkit/algo/learning"
	"go-toolkit/ds/matrix/dense"
)

// Classes returns sorted distinct integer labels and their contiguous indices.
func Classes(x dense.Matrix[float64], labels []int) ([]int, []int, error) {
	if err := Matrix(x); err != nil {
		return nil, nil, err
	}
	if len(labels) != x.Rows() {
		return nil, nil, learning.ErrDimension
	}
	classes := slices.Clone(labels)
	slices.Sort(classes)
	classes = slices.Compact(classes)
	indices := make([]int, len(labels))
	for i, y := range labels {
		indices[i] = sort.SearchInts(classes, y)
	}
	return classes, indices, nil
}

func Prediction(x dense.Matrix[float64], features int) error {
	if features == 0 {
		return learning.ErrNotFitted
	}
	if !x.Valid() || x.Cols() != features {
		return learning.ErrDimension
	}
	return Values(x.Data())
}
