package bitwise

import (
	"math/bits"
	"testing"
)

var wordSink uint64
var indexSink int

func BenchmarkPopCount(b *testing.B) {
	b.Run("generic", func(b *testing.B) {
		b.ReportAllocs()
		var acc int
		for i := 0; i < b.N; i++ {
			acc += PopCount(uint64(i) * 0x9e3779b97f4a7c15)
		}
		indexSink = acc
	})
	b.Run("stdlib", func(b *testing.B) {
		b.ReportAllocs()
		var acc int
		for i := 0; i < b.N; i++ {
			acc += bits.OnesCount64(uint64(i) * 0x9e3779b97f4a7c15)
		}
		indexSink = acc
	})
}

func BenchmarkSelect(b *testing.B) {
	const word uint64 = 0xfedcba9876543210
	b.ReportAllocs()
	var acc int
	for i := 0; i < b.N; i++ {
		v, _ := Select(word, i%32)
		acc += v
	}
	indexSink = acc
}

func BenchmarkCompress(b *testing.B) {
	for _, c := range []struct {
		name string
		mask uint64
	}{
		{"sparse", 0x0000000100010011},
		{"alternating", 0x5555555555555555},
		{"dense", ^uint64(0)},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			var acc uint64
			for i := 0; i < b.N; i++ {
				acc ^= Compress(uint64(i)*0x9e3779b97f4a7c15, c.mask)
			}
			wordSink = acc
		})
	}
}

func BenchmarkMorton2D(b *testing.B) {
	b.ReportAllocs()
	var acc uint64
	for i := 0; i < b.N; i++ {
		acc ^= MortonEncode2D(uint32(i), uint32(i)*17)
	}
	wordSink = acc
}
