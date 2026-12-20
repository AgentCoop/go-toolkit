package preprocessing_test

import (
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/preprocessing"
	"go-toolkit/ds/matrix/dense"
	"math"
	"slices"
	"testing"
)

func matrix(t *testing.T, r, c int, x []float64) dense.Matrix[float64] {
	t.Helper()
	m, err := dense.New(r, c, x)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
func near(t *testing.T, a, b []float64) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatal(a, b)
	}
	for i, v := range a {
		if math.IsNaN(v) || math.Abs(v-b[i]) > 1e-12 {
			t.Fatal(i, v, b[i])
		}
	}
}
func TestScalers(t *testing.T) {
	x := matrix(t, 3, 2, []float64{1, 7, 2, 7, 3, 7})
	s, err := preprocessing.FitStandardScaler(x)
	if err != nil {
		t.Fatal(err)
	}
	near(t, s.Mean(), []float64{2, 7})
	near(t, s.Scale(), []float64{math.Sqrt(2.0 / 3), 1})
	z, err := s.Transform(x)
	if err != nil {
		t.Fatal(err)
	}
	near(t, z.Data(), []float64{-math.Sqrt(1.5), 0, 0, 0, math.Sqrt(1.5), 0})
	r, err := s.InverseTransform(z)
	if err != nil {
		t.Fatal(err)
	}
	near(t, r.Data(), x.Data())
	m, err := preprocessing.FitMinMaxScaler(x)
	if err != nil {
		t.Fatal(err)
	}
	z, err = m.Transform(x)
	if err != nil {
		t.Fatal(err)
	}
	near(t, z.Data(), []float64{0, 0, .5, 0, 1, 0})
	r, err = m.InverseTransform(z)
	if err != nil {
		t.Fatal(err)
	}
	near(t, r.Data(), x.Data())
	if _, err = s.Transform(matrix(t, 1, 1, []float64{1})); !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
	var unfitted *preprocessing.StandardScaler
	if _, err = unfitted.Transform(x); !errors.Is(err, learning.ErrNotFitted) {
		t.Fatal(err)
	}
	normalized, err := preprocessing.L2NormalizeRows(matrix(t, 3, 2, []float64{3, 4, 0, 0, math.MaxFloat64, math.MaxFloat64}))
	if err != nil {
		t.Fatal(err)
	}
	near(t, normalized.Data(), []float64{.6, .8, 0, 0, math.Sqrt(.5), math.Sqrt(.5)})
}
func TestImputationAndEncoding(t *testing.T) {
	x := matrix(t, 3, 2, []float64{1, math.NaN(), 3, 2, math.NaN(), 4})
	im, err := preprocessing.FitMeanImputer(x)
	if err != nil {
		t.Fatal(err)
	}
	r, err := im.Transform(x)
	if err != nil {
		t.Fatal(err)
	}
	near(t, r.Data(), []float64{1, 3, 3, 2, 2, 4})
	if !math.IsNaN(x.At(0, 1)) {
		t.Fatal("mutated data")
	}
	if _, err = preprocessing.FitMeanImputer(matrix(t, 1, 1, []float64{math.NaN()})); !errors.Is(err, learning.ErrNonFinite) {
		t.Fatal(err)
	}
	enc, err := preprocessing.FitLabelEncoder([]string{"dog", "cat", "dog"})
	if err != nil {
		t.Fatal(err)
	}
	codes, err := enc.Transform([]string{"dog", "cat"})
	if err != nil || !slices.Equal(codes, []int{1, 0}) {
		t.Fatal(codes, err)
	}
	one, err := enc.OneHot([]string{"dog", "cat"})
	if err != nil {
		t.Fatal(err)
	}
	near(t, one.Data(), []float64{0, 1, 1, 0})
	if _, err = enc.Transform([]string{"bird"}); !errors.Is(err, learning.ErrInvalidLabel) {
		t.Fatal(err)
	}
}
