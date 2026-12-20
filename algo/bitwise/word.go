// Package bitwise implements stateless algorithms over unsigned integer
// words. Bit zero is the least-significant bit. Word size is determined
// by the type, including named unsigned types and the platform's uint size.
package bitwise

import "math/bits"

// Word is an unsigned integer or a named type with an unsigned underlying type.
type Word interface {
	~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uint | ~uintptr
}

// Width returns the number of bits in T.
func Width[T Word]() int { return bits.Len64(uint64(^T(0))) }

// BitLen returns the minimum number of bits required to represent x.
// Zero has length zero.
func BitLen[T Word](x T) int { return bits.Len64(uint64(x)) }

// PopCount returns the number of set bits in x.
func PopCount[T Word](x T) int { return bits.OnesCount64(uint64(x)) }

// LeadingZeros counts zeros from the most-significant bit of T.
// For zero, the result is Width[T]().
func LeadingZeros[T Word](x T) int { return Width[T]() - BitLen(x) }

// TrailingZeros counts zeros from the least-significant bit of T.
// For zero, the result is Width[T]().
func TrailingZeros[T Word](x T) int {
	if x == 0 {
		return Width[T]()
	}
	return bits.TrailingZeros64(uint64(x))
}

// Parity returns true if x contains an odd number of set bits.
func Parity[T Word](x T) bool { return PopCount(x)&1 != 0 }

// HammingDistance returns the number of bit positions at which a and b differ.
func HammingDistance[T Word](a, b T) int { return PopCount(a ^ b) }

// Reverse returns x with the order of the bits in T reversed.
func Reverse[T Word](x T) T {
	return T(bits.Reverse64(uint64(x)) >> (64 - Width[T]()))
}

// RotateLeft rotates x within its type width. A negative shift rotates right.
// Shifts of any magnitude are accepted, including the minimum int.
func RotateLeft[T Word](x T, shift int) T {
	w := Width[T]()
	k := shift & (w - 1)
	return x<<k | x>>(w-k)
}

// LowestSetBit isolates the least-significant set bit, or returns zero.
func LowestSetBit[T Word](x T) T { return x & -x }

// ClearLowestSetBit clears the least-significant set bit, or returns zero.
func ClearLowestSetBit[T Word](x T) T { return x & (x - 1) }

// HighestSetBit isolates the most-significant set bit, or returns zero.
func HighestSetBit[T Word](x T) T {
	if x == 0 {
		return 0
	}
	return T(1) << (BitLen(x) - 1)
}

// IsPowerOfTwo reports whether x is a nonzero power of two.
func IsPowerOfTwo[T Word](x T) bool { return x != 0 && ClearLowestSetBit(x) == 0 }

// FloorPowerOfTwo returns the greatest power of two no larger than x,
// or zero when x is zero.
func FloorPowerOfTwo[T Word](x T) T { return HighestSetBit(x) }

// CeilPowerOfTwo returns the smallest representable power of two at least x.
// Zero rounds to one; ok is false (and the result is zero) on overflow.
func CeilPowerOfTwo[T Word](x T) (value T, ok bool) {
	if x <= 1 {
		return 1, true
	}
	n := BitLen(x - 1)
	if n >= Width[T]() {
		return 0, false
	}
	return T(1) << n, true
}

// AlignDown rounds x down to a multiple of alignment. Alignment must be
// a nonzero power of two; invalid alignment returns zero, false.
func AlignDown[T Word](x, alignment T) (value T, ok bool) {
	if !IsPowerOfTwo(alignment) {
		return 0, false
	}
	return x &^ (alignment - 1), true
}

// AlignUp rounds x up to a multiple of alignment. It reports false for
// invalid alignment or overflow and never silently wraps.
func AlignUp[T Word](x, alignment T) (value T, ok bool) {
	if !IsPowerOfTwo(alignment) {
		return 0, false
	}
	mask := alignment - 1
	if x > ^T(0)-mask {
		return 0, false
	}
	return (x + mask) &^ mask, true
}
