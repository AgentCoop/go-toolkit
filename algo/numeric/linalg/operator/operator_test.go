package operator

import (
	"context"
	"errors"
	"go-toolkit/ds/matrix/sparse/csc"
	"math"
	"slices"
	"testing"
)

func TestOperators(t *testing.T) {
	ctx := context.Background()
	dense := []complex128{1, 2 + 1i, 0, 3}
	d, err := NewDense(2, dense)
	if err != nil {
		t.Fatal(err)
	}
	p, _ := csc.NewPattern(2, 2, []csc.Coordinate{{Row: 0, Col: 0}, {Row: 0, Col: 1}, {Row: 1, Col: 1}})
	s, err := NewCSC(p, []complex128{1, 2 + 1i, 3})
	if err != nil {
		t.Fatal(err)
	}
	clear(dense)
	f, err := NewFunc(2, func(_ context.Context, out, in []complex128) error {
		out[0] = in[0] + (2+1i)*in[1]
		out[1] = 3 * in[1]
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range []Operator[complex128]{d, s, f} {
		src := []complex128{1, 2}
		dst := make([]complex128, 2)
		if err := a.Apply(ctx, dst, src); err != nil || !slices.Equal(dst, []complex128{5 + 2i, 6}) || !slices.Equal(src, []complex128{1, 2}) {
			t.Fatal(dst, src, err)
		}
		c, cancel := context.WithCancel(ctx)
		cancel()
		if err := a.Apply(c, dst, src); !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		if err := a.Apply(ctx, dst, src[:1]); !errors.Is(err, ErrDimension) {
			t.Fatal(err)
		}
	}
	if _, err := NewDense(1, []float64{math.Inf(1)}); !errors.Is(err, ErrNonFinite) {
		t.Fatal(err)
	}
}
