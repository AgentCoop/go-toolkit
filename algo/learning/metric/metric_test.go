package metric_test

import (
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/metric"
	"math"
	"testing"
)

func near(t *testing.T, v, w float64, err error) {
	t.Helper()
	if err != nil || math.IsNaN(v) || math.Abs(v-w) > 1e-12 {
		t.Fatal(v, w, err)
	}
}
func TestRegressionMetrics(t *testing.T) {
	y, p := []float64{1, 2, 3}, []float64{1, 2, 4}
	v, e := metric.R2(y, p)
	near(t, v, .5, e)
	v, e = metric.RMSE(y, p)
	near(t, v, math.Sqrt(1.0/3), e)
	v, e = metric.R2([]float64{1, 1}, []float64{1, 1})
	near(t, v, 1, e)
	v, e = metric.R2([]float64{1, 1}, []float64{1, 2})
	near(t, v, 0, e)
}
func TestClassificationMetrics(t *testing.T) {
	c, err := metric.BinaryConfusion([]int{1, 1, 0, 0}, []int{1, 0, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	near(t, c.Precision(), .5, nil)
	near(t, c.Recall(), .5, nil)
	near(t, c.F1(), .5, nil)
	near(t, c.Accuracy(), .5, nil)
	v, e := metric.Accuracy([]string{"a", "b"}, []string{"a", "a"})
	near(t, v, .5, e)
	for _, tc := range []struct {
		s    []float64
		want float64
	}{
		{[]float64{0, 1, 2, 3}, 1}, {[]float64{3, 2, 1, 0}, 0}, {[]float64{1, 1, 1, 1}, .5}, {[]float64{0, 1, 1, 2}, .875},
	} {
		v, e = metric.ROCAUC([]int{0, 0, 1, 1}, tc.s)
		near(t, v, tc.want, e)
	}
	if _, err = metric.ROCAUC([]int{1, 1}, []float64{1, 2}); !errors.Is(err, learning.ErrInvalidLabel) {
		t.Fatal(err)
	}
}
