package loss_test

import (
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/loss"
	"math"
	"testing"
)

func near(t *testing.T, v, w float64, err error) {
	t.Helper()
	if err != nil || math.IsNaN(v) || math.Abs(v-w) > 1e-12 {
		t.Fatal(v, w, err)
	}
}
func TestLosses(t *testing.T) {
	y, p := []float64{1, 2}, []float64{3, 2}
	v, err := loss.MSE(y, p)
	near(t, v, 2, err)
	v, err = loss.MAE(y, p)
	near(t, v, 1, err)
	v, err = loss.Huber(y, p, 1)
	near(t, v, .75, err)
	v, err = loss.BinaryCrossEntropy([]float64{0, 1}, []float64{.25, .75})
	near(t, v, -math.Log(.75), err)
	v, err = loss.BinaryCrossEntropyLogits([]float64{1, 0}, []float64{1000, -1000})
	near(t, v, 0, err)
	v, err = loss.BinaryCrossEntropyLogits([]float64{0, 1}, []float64{1000, -1000})
	near(t, v, 1000, err)
	v, err = loss.BinaryCrossEntropy([]float64{1}, []float64{0})
	if err != nil || !math.IsInf(v, 1) {
		t.Fatal(v, err)
	}
	if _, err = loss.MSE(nil, nil); !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
	if _, err = loss.MAE([]float64{math.NaN()}, []float64{0}); !errors.Is(err, learning.ErrNonFinite) {
		t.Fatal(err)
	}
	if _, err = loss.BinaryCrossEntropyLogits([]float64{2}, []float64{0}); !errors.Is(err, learning.ErrInvalidLabel) {
		t.Fatal(err)
	}
}
