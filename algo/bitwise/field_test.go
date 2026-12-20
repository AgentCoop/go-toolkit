package bitwise

import (
	"math"
	"math/bits"
	"testing"
)

func TestFieldsExhaustive8(t *testing.T) {
	for start := 0; start <= 8; start++ {
		for length := 0; length <= 8-start; length++ {
			wantMask := uint8(((1 << length) - 1) << start)
			mask, ok := RangeMask[uint8](start, length)
			if !ok || mask != wantMask {
				t.Fatalf("mask %d,%d: %08b", start, length, mask)
			}
			for n := 0; n < 256; n++ {
				x := uint8(n)
				f, ok := Extract(x, start, length)
				if !ok || int(f) != (n&int(mask))>>start {
					t.Fatalf("extract %d", n)
				}
				for v := 0; v < (1 << length); v++ {
					got, ok := Insert(x, uint8(v), start, length)
					want := (x &^ mask) | (uint8(v) << start)
					if !ok || got != want {
						t.Fatalf("insert %d,%d,%d,%d", n, v, start, length)
					}
					back, ok := Extract(got, start, length)
					if !ok || back != uint8(v) {
						t.Fatal("insert/extract mismatch")
					}
				}
				if length < 8 {
					if _, ok := Insert(x, uint8(1<<length), start, length); ok {
						t.Fatal("accepted oversized value")
					}
				}
			}
		}
	}
	for _, r := range [][2]int{{-1, 1}, {0, -1}, {9, 0}, {8, 1}, {1, 8}, {math.MaxInt, math.MaxInt}, {math.MinInt, 1}, {0, math.MaxInt}} {
		if mask, ok := RangeMask[uint8](r[0], r[1]); ok || mask != 0 {
			t.Fatalf("invalid range %v", r)
		}
		if _, ok := Extract(uint8(255), r[0], r[1]); ok {
			t.Fatal("accepted invalid extract")
		}
		if _, ok := Insert(uint8(255), uint8(0), r[0], r[1]); ok {
			t.Fatal("accepted invalid insert")
		}
	}
	if LowMask[uint64](math.MaxInt) != math.MaxUint64 || LowMask[uint64](math.MinInt) != 0 {
		t.Fatal("clamping")
	}
}

func TestSingleBits(t *testing.T) {
	for n := 0; n < 256; n++ {
		x := uint8(n)
		for i := 0; i < 8; i++ {
			b := uint8(1) << i
			if got, ok := TestBit(x, i); !ok || got != (x&b != 0) {
				t.Fatal("test bit")
			}
			if got, ok := SetBit(x, i); !ok || got != x|b {
				t.Fatal("set bit")
			}
			if got, ok := ClearBit(x, i); !ok || got != x&^b {
				t.Fatal("clear bit")
			}
			if got, ok := ToggleBit(x, i); !ok || got != x^b {
				t.Fatal("toggle bit")
			}
		}
	}
	for _, i := range []int{-1, 8, math.MaxInt, math.MinInt} {
		if val, ok := TestBit(uint8(255), i); val || ok {
			t.Fatal("invalid test")
		}
		if val, ok := SetBit(uint8(255), i); val != 0 || ok {
			t.Fatal("invalid set")
		}
		if val, ok := ClearBit(uint8(255), i); val != 0 || ok {
			t.Fatal("invalid clear")
		}
		if val, ok := ToggleBit(uint8(255), i); val != 0 || ok {
			t.Fatal("invalid toggle")
		}
	}
}

func TestCompressExpandExhaustive8(t *testing.T) {
	for m := 0; m < 256; m++ {
		mask := uint8(m)
		for i := 0; i < 256; i++ {
			x := uint8(i)
			var packed, expanded uint8
			j := 0
			for b := 0; b < 8; b++ {
				if mask&(1<<b) == 0 {
					continue
				}
				if x&(1<<b) != 0 {
					packed |= 1 << j
				}
				if x&(1<<j) != 0 {
					expanded |= 1 << b
				}
				j++
			}
			if Compress(x, mask) != packed || Expand(x, mask) != expanded || Expand(Compress(x, mask), mask) != x&mask ||
				Compress(Expand(x, mask), mask) != x&LowMask[uint8](bits.OnesCount8(mask)) {
				t.Fatalf("x=%08b mask=%08b", x, mask)
			}
		}
	}
}

func FuzzCompressExpand(f *testing.F) {
	f.Add(uint64(0), uint64(0))
	f.Add(uint64(math.MaxUint64), uint64(math.MaxUint64))
	f.Add(uint64(0x0123456789abcdef), uint64(0x5555555555555555))
	f.Fuzz(func(t *testing.T, x, mask uint64) {
		if Expand(Compress(x, mask), mask) != x&mask {
			t.Fatal("compress/expand")
		}
		if Compress(Expand(x, mask), mask) != x&LowMask[uint64](PopCount(mask)) {
			t.Fatal("expand/compress")
		}
	})
}
