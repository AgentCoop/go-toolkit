package cpu

import (
	"go-toolkit/compute/backend/cpu/features"
	"testing"
)

func TestSIMDReferenceKernels(t *testing.T) {
	for _, wide := range []bool{false, true} {
		if wide && !features.AVX512() || !wide && !features.AVX2() {
			continue
		}
		t.Run(map[bool]string{false: "AVX2", true: "AVX512"}[wide], func(t *testing.T) {
			y32, x32 := make([]float32, 65), make([]float32, 65)
			y64, x64 := make([]float64, 65), make([]float64, 65)
			for i := range y32 {
				y32[i] = float32(i + 1)
				x32[i] = float32(i - 7)
				y64[i] = float64(i + 1)
				x64[i] = float64(i - 7)
			}
			if wide {
				axpy32AVX512(y32[1:], x32[1:], 2)
				scale32AVX512(y32[1:], 3)
				axpy64AVX512(y64[1:], x64[1:], 2)
				scale64AVX512(y64[1:], 3)
			} else {
				axpy32AVX2(y32[1:], x32[1:], 2)
				scale32AVX2(y32[1:], 3)
				axpy64AVX2(y64[1:], x64[1:], 2)
				scale64AVX2(y64[1:], 3)
			}
			if y32[0] != 1 || y64[0] != 1 {
				t.Fatal("modified prefix")
			}
			for i := 1; i < len(y32); i++ {
				want := 3 * (i + 1 + 2*(i-7))
				if y32[i] != float32(want) || y64[i] != float64(want) {
					t.Fatalf("index %d: %v %v want %v", i, y32[i], y64[i], want)
				}
			}
		})
	}
}
