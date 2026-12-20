package bitwise

import (
	"math"
	"math/bits"
	"testing"
)

type flags uint16

func checkWidth[T Word](t *testing.T, want int) {
	t.Helper()
	if got := Width[T](); got != want {
		t.Fatalf("width=%d want %d", got, want)
	}
	if got := LeadingZeros(T(0)); got != want {
		t.Fatalf("leading zeros=%d", got)
	}
	if got := TrailingZeros(T(0)); got != want {
		t.Fatalf("trailing zeros=%d", got)
	}
	top := T(1) << (want - 1)
	if Reverse(T(1)) != top || RotateLeft(T(1), -1) != top || RotateLeft(top, 1) != 1 {
		t.Fatal("width-sensitive reverse or rotate")
	}
	if RotateLeft(top, math.MinInt) != top || RotateLeft(top, want) != top {
		t.Fatal("extreme rotation")
	}
	if v, ok := CeilPowerOfTwo(top); !ok || v != top {
		t.Fatal("highest power", v, ok)
	}
	if v, ok := CeilPowerOfTwo(top + 1); ok || v != 0 {
		t.Fatal("power overflow", v, ok)
	}
	if v, ok := AlignUp(top, top); !ok || v != top {
		t.Fatal("highest aligned", v, ok)
	}
	if v, ok := AlignUp(top+1, top); ok || v != 0 {
		t.Fatal("alignment overflow", v, ok)
	}
	if mask, ok := RangeMask[T](0, want); !ok || mask != ^T(0) {
		t.Fatal("full mask", mask, ok)
	}
	if got, ok := Insert(^T(0), T(0), 0, want); !ok || got != 0 {
		t.Fatal("clear whole word", got, ok)
	}
}

func TestWordWidths(t *testing.T) {
	checkWidth[uint8](t, 8)
	checkWidth[uint16](t, 16)
	checkWidth[uint32](t, 32)
	checkWidth[uint64](t, 64)
	checkWidth[uint](t, bits.UintSize)
	checkWidth[uintptr](t, bits.UintSize)
	checkWidth[flags](t, 16)
}

func TestWordExhaustive8(t *testing.T) {
	for n := 0; n < 256; n++ {
		x := uint8(n)
		if PopCount(x) != bits.OnesCount8(x) || BitLen(x) != bits.Len8(x) || LeadingZeros(x) != bits.LeadingZeros8(x) || TrailingZeros(x) != bits.TrailingZeros8(x) || Reverse(x) != bits.Reverse8(x) {
			t.Fatalf("word operations: %08b", x)
		}
		if Parity(x) != (bits.OnesCount8(x)%2 == 1) || IsPowerOfTwo(x) != (bits.OnesCount8(x) == 1) {
			t.Fatalf("parity/power: %08b", x)
		}
		for k := -16; k <= 16; k++ {
			if RotateLeft(x, k) != bits.RotateLeft8(x, k) {
				t.Fatalf("rotate %08b by %d", x, k)
			}
		}
		var lo, hi uint8
		for bit := 0; bit < 8; bit++ {
			b := uint8(1) << bit
			if x&b != 0 {
				if lo == 0 {
					lo = b
				}
				hi = b
			}
		}
		if LowestSetBit(x) != lo || HighestSetBit(x) != hi || ClearLowestSetBit(x) != x&^lo || FloorPowerOfTwo(x) != hi {
			t.Fatalf("set-bit properties: %08b", x)
		}
		ceiling := 1
		for ceiling < n {
			ceiling *= 2
		}
		actual, ok := CeilPowerOfTwo(x)
		if ok != (ceiling <= 255) || (ok && int(actual) != ceiling) {
			t.Fatalf("ceil(%d)=%d,%t", n, actual, ok)
		}
		for a := 1; a <= 128; a *= 2 {
			down, ok := AlignDown(x, uint8(a))
			if !ok || int(down) != n/a*a {
				t.Fatalf("align down %d,%d", n, a)
			}
			want := (n + a - 1) / a * a
			up, ok := AlignUp(x, uint8(a))
			if ok != (want <= 255) || (ok && int(up) != want) {
				t.Fatalf("align up %d,%d = %d,%t", n, a, up, ok)
			}
		}
	}
	for _, a := range []uint8{0, 3, 7, 255} {
		if _, ok := AlignUp(uint8(123), a); ok {
			t.Fatalf("invalid alignment %d", a)
		}
		if _, ok := AlignDown(uint8(123), a); ok {
			t.Fatalf("invalid alignment %d", a)
		}
	}
	if HammingDistance(uint16(0b1100), uint16(0b1010)) != 2 {
		t.Fatal("hamming")
	}
}
