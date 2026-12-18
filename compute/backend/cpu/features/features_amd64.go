//go:build amd64

package features

func cpuid(leaf, subleaf uint32) (a, b, c, d uint32)
func xgetbv() (a, d uint32)

var avx2 = detectAVX2()

func detectAVX2() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	_, _, c, _ := cpuid(1, 0)
	const osxsave = 1 << 27
	const avx = 1 << 28
	if c&(osxsave|avx) != (osxsave | avx) {
		return false
	}
	a, _ := xgetbv()
	if a&6 != 6 {
		return false
	}
	_, b, _, _ := cpuid(7, 0)
	return b&(1<<5) != 0
}

var avx512 = detectAVX512()

func detectAVX512() bool {
	if !avx2 {
		return false
	}
	a, _ := xgetbv()
	if a&0xe6 != 0xe6 {
		return false
	}
	_, b, _, _ := cpuid(7, 0)
	return b&(1<<16) != 0
}
