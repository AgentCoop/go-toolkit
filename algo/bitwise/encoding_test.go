package bitwise

import (
	"math"
	"math/rand"
	"testing"
)

func TestGrayCode(t *testing.T) {
	for n := 0; n < 256; n++ {
		x := uint8(n)
		g := GrayEncode(x)
		if GrayDecode(g) != x {
			t.Fatal(x, g)
		}
		if n > 0 && HammingDistance(GrayEncode(x-1), g) != 1 {
			t.Fatal("Gray adjacency", x)
		}
	}
	if GrayDecode(GrayEncode(uint64(math.MaxUint64))) != math.MaxUint64 {
		t.Fatal("full width")
	}
}

func TestMorton(t *testing.T) {
	const max3 uint32 = 1<<21 - 1
	r := rand.New(rand.NewSource(42))
	check2 := func(x, y uint32) {
		t.Helper()
		var want uint64
		for i := 0; i < 32; i++ {
			want |= uint64((x>>i)&1) << (2 * i)
			want |= uint64((y>>i)&1) << (2*i + 1)
		}
		code := MortonEncode2D(x, y)
		xx, yy := MortonDecode2D(code)
		if code != want || xx != x || yy != y {
			t.Fatalf("2D (%d,%d): %x want %x, decoded %d,%d", x, y, code, want, xx, yy)
		}
	}
	check3 := func(x, y, z uint32) {
		t.Helper()
		var want uint64
		for i := 0; i < 21; i++ {
			want |= uint64((x>>i)&1) << (3 * i)
			want |= uint64((y>>i)&1) << (3*i + 1)
			want |= uint64((z>>i)&1) << (3*i + 2)
		}
		code, ok := MortonEncode3D(x, y, z)
		if !ok || code != want {
			t.Fatalf("3D (%d,%d,%d): %x want %x", x, y, z, code, want)
		}
		xx, yy, zz, ok := MortonDecode3D(code)
		if !ok || xx != x || yy != y || zz != z {
			t.Fatal("3D roundtrip", x, y, z, xx, yy, zz)
		}
	}
	check2(0, 0)
	check2(math.MaxUint32, math.MaxUint32)
	check3(0, 0, 0)
	check3(max3, max3, max3)
	for i := 0; i < 10000; i++ {
		x, y, z := r.Uint32(), r.Uint32(), r.Uint32()
		check2(x, y)
		check3(x&max3, y&max3, z&max3)
	}
	for _, v := range [][3]uint32{{1 << 21, 0, 0}, {0, 1 << 21, 0}, {0, 0, 1 << 21}, {math.MaxUint32, 0, 0}} {
		if _, ok := MortonEncode3D(v[0], v[1], v[2]); ok {
			t.Fatal("overflow", v)
		}
	}
	if _, _, _, ok := MortonDecode3D(1 << 63); ok {
		t.Fatal("invalid code")
	}
}

func FuzzEncoding(f *testing.F) {
	f.Add(uint64(0))
	f.Add(uint64(math.MaxUint64))
	f.Add(uint64(0x123456789abcdef0))
	f.Fuzz(func(t *testing.T, x uint64) {
		if GrayDecode(GrayEncode(x)) != x || Reverse(Reverse(x)) != x {
			t.Fatal("word roundtrip")
		}
		a, b := MortonDecode2D(x)
		if MortonEncode2D(a, b) != x {
			t.Fatal("Morton 2D roundtrip")
		}
		code := x & math.MaxInt64
		a, b, c, ok := MortonDecode3D(code)
		if !ok {
			t.Fatal("3D decode")
		}
		back, ok := MortonEncode3D(a, b, c)
		if !ok || back != code {
			t.Fatal("Morton 3D roundtrip")
		}
	})
}
