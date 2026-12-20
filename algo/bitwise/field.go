package bitwise

// LowMask returns a word with the n least-significant bits set. Counts
// <= 0 produce zero; counts >= Width[T]() produce an all-ones word.
func LowMask[T Word](n int) T {
	if n <= 0 {
		return 0
	}
	if n >= Width[T]() {
		return ^T(0)
	}
	return (T(1) << n) - 1
}

// RangeMask returns a mask of length bits starting at offset. A range must
// lie wholly inside T; a zero-length range at the word boundary is valid.
// Invalid ranges return zero, false.
func RangeMask[T Word](offset, length int) (mask T, ok bool) {
	w := Width[T]()
	if offset < 0 || offset > w || length < 0 || length > w-offset {
		return 0, false
	}
	return LowMask[T](length) << offset, true
}

// TestBit reports the bit value and whether index is within the word.
func TestBit[T Word](x T, index int) (set, ok bool) {
	mask, ok := RangeMask[T](index, 1)
	return x&mask != 0, ok
}

// SetBit sets the specified bit. Invalid indices return zero, false.
func SetBit[T Word](x T, index int) (T, bool) {
	mask, ok := RangeMask[T](index, 1)
	if !ok {
		return 0, false
	}
	return x | mask, true
}

// ClearBit clears the specified bit. Invalid indices return zero, false.
func ClearBit[T Word](x T, index int) (T, bool) {
	mask, ok := RangeMask[T](index, 1)
	if !ok {
		return 0, false
	}
	return x &^ mask, true
}

// ToggleBit toggles the specified bit. Invalid indices return zero, false.
func ToggleBit[T Word](x T, index int) (T, bool) {
	mask, ok := RangeMask[T](index, 1)
	if !ok {
		return 0, false
	}
	return x ^ mask, true
}

// Extract returns a right-aligned bit field of the given length and offset.
// Invalid ranges return zero, false.
func Extract[T Word](x T, offset, length int) (T, bool) {
	mask, ok := RangeMask[T](offset, length)
	if !ok {
		return 0, false
	}
	return (x & mask) >> offset, true
}

// Insert replaces a bit field without changing other bits. It rejects an
// invalid range or a value that does not fit in the field (no truncation).
// A zero-length field can only accept zero.
func Insert[T Word](x, value T, offset, length int) (T, bool) {
	mask, ok := RangeMask[T](offset, length)
	if !ok || value&^LowMask[T](length) != 0 {
		return 0, false
	}
	return (x &^ mask) | (value << offset), true
}

// Compress packs bits selected by mask into contiguous low bits, preserving
// their order from least significant to most significant. Equivalent to
// parallel bit extract (PEXT). Bits outside mask are discarded.
// Runs in O(popcount(mask)) time.
func Compress[T Word](x, mask T) T {
	var result T
	for bit := T(1); mask != 0; bit <<= 1 {
		if x&LowestSetBit(mask) != 0 {
			result |= bit
		}
		mask = ClearLowestSetBit(mask)
	}
	return result
}

// Expand deposits contiguous low bits of x into positions selected by mask,
// preserving their order. Equivalent to parallel bit deposit (PDEP). Excess
// source bits are discarded. Runs in O(popcount(mask)) time.
func Expand[T Word](x, mask T) T {
	var result T
	for mask != 0 {
		if x&1 != 0 {
			result |= LowestSetBit(mask)
		}
		x >>= 1
		mask = ClearLowestSetBit(mask)
	}
	return result
}
