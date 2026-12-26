package ensemble

import (
	"encoding/json"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
	"go-toolkit/algo/learning/tree"
	"sort"
)

type forestState struct {
	Features      int
	Classes       []int
	Trees         []json.RawMessage
	Initial, Rate float64
}

func packTrees[T interface{ MarshalBinary() ([]byte, error) }](trees []T) ([]json.RawMessage, error) {
	v := make([]json.RawMessage, len(trees))
	for i, t := range trees {
		b, err := t.MarshalBinary()
		if err != nil {
			return nil, err
		}
		v[i] = b
	}
	return v, nil
}
func (m *ForestClassifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.forest_classifier", forestState{Features: m.features, Classes: m.classes, Trees: v})
}
func (m *ForestClassifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s forestState
	if err := modelio.Decode(b, "ensemble.forest_classifier", &s); err != nil {
		return err
	}
	if s.Features < 1 || !modelio.Classes(s.Classes) || len(s.Trees) == 0 {
		return learning.ErrInvalidOption
	}
	ts := make([]*tree.Classifier, len(s.Trees))
	cols := make([][]int, len(ts))
	for i, b := range s.Trees {
		t := new(tree.Classifier)
		if err := t.UnmarshalBinary(b); err != nil {
			return err
		}
		if t.FeatureCount() != s.Features {
			return learning.ErrDimension
		}
		c := t.Classes()
		for j, l := range c {
			k := sort.SearchInts(s.Classes, l)
			if k == len(s.Classes) || s.Classes[k] != l {
				return learning.ErrInvalidLabel
			}
			c[j] = k
		}
		ts[i], cols[i] = t, c
	}
	*m = ForestClassifier{s.Features, s.Classes, ts, cols}
	return nil
}
func unpackRegressors(s forestState) ([]*tree.Regressor, error) {
	if s.Features < 1 || len(s.Trees) == 0 || len(s.Classes) != 0 {
		return nil, learning.ErrInvalidOption
	}
	ts := make([]*tree.Regressor, len(s.Trees))
	for i, b := range s.Trees {
		t := new(tree.Regressor)
		if err := t.UnmarshalBinary(b); err != nil {
			return nil, err
		}
		if t.FeatureCount() != s.Features {
			return nil, learning.ErrDimension
		}
		ts[i] = t
	}
	return ts, nil
}
func (m *ForestRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.forest_regressor", forestState{Features: m.features, Trees: v})
}
func (m *ForestRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s forestState
	if err := modelio.Decode(b, "ensemble.forest_regressor", &s); err != nil {
		return err
	}
	ts, err := unpackRegressors(s)
	if err != nil {
		return err
	}
	*m = ForestRegressor{s.Features, ts}
	return nil
}
func (m *GradientBoostingRegressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.trees) == 0 {
		return nil, learning.ErrNotFitted
	}
	v, err := packTrees(m.trees)
	if err != nil {
		return nil, err
	}
	return modelio.Encode("ensemble.gradient_boosting", forestState{Features: m.features, Trees: v, Initial: m.initial, Rate: m.rate})
}
func (m *GradientBoostingRegressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s forestState
	if err := modelio.Decode(b, "ensemble.gradient_boosting", &s); err != nil {
		return err
	}
	ts, err := unpackRegressors(s)
	if err != nil {
		return err
	}
	if !check.Finite(s.Initial) || !(s.Rate > 0 && s.Rate <= 1) {
		return learning.ErrInvalidOption
	}
	*m = GradientBoostingRegressor{s.Features, s.Initial, s.Rate, ts}
	return nil
}
