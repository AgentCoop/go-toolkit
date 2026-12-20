package bitwise

import (
	"math"
	"math/bits"
	"slices"
	"testing"
)

func TestSetBitRankSelect(t *testing.T) {
	for n := 0; n < 256; n++ {
		x := uint8(n)
		want := []int{}
		for i := 0; i < 8; i++ {
			if x&(1<<i) != 0 {
				want = append(want, i)
			}
		}
		seq := SetBits(x)
		for j := 0; j < 2; j++ {
			if actual := slices.Collect(seq); !slices.Equal(actual, want) {
				t.Fatalf("SetBits(%d) = %v want %v", x, actual, want)
			}
		}
		for i := -1; i <= 9; i++ {
			count := 0
			for _, p := range want {
				if p < i {
					count++
				}
			}
			if Rank(x, i) != count {
				t.Fatalf("Rank(%d,%d)", x, i)
			}
		}
		for k := -1; k <= 8; k++ {
			idx, ok := Select(x, k)
			if k < 0 || k >= len(want) {
				if ok || idx != 0 {
					t.Fatal("invalid select")
				}
				continue
			}
			if !ok || idx != want[k] {
				t.Fatalf("Select(%d,%d) = %d %t expected %d", x, k, idx, ok, want[k])
			}
		}
	}
	for i := 0; i < 64; i++ {
		if p, ok := Select(uint64(math.MaxUint64), i); !ok || p != i {
			t.Fatal("full-width select", i, p, ok)
		}
	}
	if p, ok := Select(uint64(1)<<63, 0); !ok || p != 63 {
		t.Fatal("highest select", p, ok)
	}
}

func TestSubmasksExhaustive8(t *testing.T) {
	for m := 0; m < 256; m++ {
		mask := uint8(m)
		want := []uint8{}
		for sub := m; sub >= 0; sub-- {
			if uint8(sub)&^mask == 0 {
				want = append(want, uint8(sub))
			}
		}
		seq := Submasks(mask)
		for i := 0; i < 2; i++ {
			if got := slices.Collect(seq); !slices.Equal(got, want) {
				t.Fatalf("submasks %08b: %v", mask, got)
			}
		}
	}
	// A dense 64-bit mask is impractical to enumerate. Stop immediately.
	count := 0
	for sub := range Submasks(uint64(math.MaxUint64)) {
		if count == 0 && sub != math.MaxUint64 {
			t.Fatal("first submask")
		}
		count++
		if count == 2 {
			break
		}
	}
	if count != 2 {
		t.Fatal("early stop")
	}
}

func TestCombinationsExhaustive8(t *testing.T) {
	for w := 0; w <= 8; w++ {
		for k := 0; k <= w; k++ {
			want := []uint8{}
			for n := 0; n < 1<<w; n++ {
				if bits.OnesCount8(uint8(n)) == k {
					want = append(want, uint8(n))
				}
			}
			seq, ok := CombinationMasks[uint8](w, k)
			if !ok {
				t.Fatal("invalid combination")
			}
			for j := 0; j < 2; j++ {
				if got := slices.Collect(seq); !slices.Equal(got, want) {
					t.Fatalf("combinations %d,%d: %v want %v", w, k, got, want)
				}
			}
		}
	}
	for n := 0; n < 256; n++ {
		want := -1
		for m := n + 1; m < 256; m++ {
			if bits.OnesCount8(uint8(m)) == bits.OnesCount8(uint8(n)) {
				want = m
				break
			}
		}
		x, ok := NextCombination(uint8(n))
		if ok != (want >= 0) || (ok && int(x) != want) || (!ok && x != 0) {
			t.Fatalf("next(%d)=%d,%t want %d", n, x, ok, want)
		}
	}
	for _, v := range [][2]int{{-1, 0}, {9, 0}, {4, -1}, {4, 5}, {math.MaxInt, 1}} {
		if seq, ok := CombinationMasks[uint8](v[0], v[1]); ok || seq != nil {
			t.Fatal("invalid combination", v)
		}
	}
	for _, k := range []int{0, 1, 63, 64} {
		seq, ok := CombinationMasks[uint64](64, k)
		if !ok {
			t.Fatal(k)
		}
		count := 0
		for mask := range seq {
			if PopCount(mask) != k {
				t.Fatal(k, mask)
			}
			count++
		}
		want := 1
		if k == 1 || k == 63 {
			want = 64
		}
		if count != want {
			t.Fatal(k, count)
		}
	}
	seq, _ := CombinationMasks[uint64](64, 32)
	count := 0
	for range seq {
		count++
		if count == 2 {
			break
		}
	}
	if count != 2 {
		t.Fatal("combination early stop")
	}
}

func TestSetBitsEarlyStop(t *testing.T) {
	seq := SetBits(uint64(1)<<63 | 1)
	for i := range seq {
		if i != 0 {
			t.Fatal("first bit", i)
		}
		break
	}
	if got := slices.Collect(seq); !slices.Equal(got, []int{0, 63}) {
		t.Fatal("iterator did not restart", got)
	}
}
