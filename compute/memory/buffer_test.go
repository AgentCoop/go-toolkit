package memory

import (
	"errors"
	"math"
	"testing"
)

func TestCheckRange(t *testing.T) {
	for _, v := range [][3]int{{0, 0, 0}, {10, 4, 6}, {math.MaxInt, math.MaxInt, 0}} {
		if err := CheckRange(v[0], v[1], v[2]); err != nil {
			t.Fatal(v, err)
		}
	}
	for _, v := range [][3]int{{-1, 0, 0}, {5, -1, 1}, {5, 0, -1}, {5, 6, 0}, {math.MaxInt, math.MaxInt, 1}, {5, 4, 2}} {
		if err := CheckRange(v[0], v[1], v[2]); !errors.Is(err, ErrBounds) {
			t.Fatal(v, err)
		}
	}
}
