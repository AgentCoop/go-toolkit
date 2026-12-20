package bitwise

import "iter"

// Rank counts set bits in positions [0,end). End is clamped to the word
// boundaries, so end <= 0 returns zero and end >= width returns PopCount(x).
func Rank[T Word](x T, end int) int { return PopCount(x & LowMask[T](end)) }

// Select returns the position of the zero-based kth set bit of x, starting
// from the least-significant end. Invalid k returns zero, false.
// Runs in O(log Width[T]()) time via rank-guided binary search.
func Select[T Word](x T, k int) (index int, ok bool) {
	if k < 0 || k >= PopCount(x) {
		return 0, false
	}
	// Halve the search interval; discard the lower half when it does
	// not contain the desired bit.
	for span := Width[T]() / 2; span > 0; span /= 2 {
		low := Rank(x, span)
		if k >= low {
			k -= low
			x >>= span
			index += span
		} else {
			x &= LowMask[T](span)
		}
	}
	return index, true
}

// SetBits returns a reusable lazy sequence of set-bit indices in ascending
// order. It yields popcount(x) values and permits early termination.
func SetBits[T Word](x T) iter.Seq[int] {
	return func(yield func(int) bool) {
		for remaining := x; remaining != 0; remaining = ClearLowestSetBit(remaining) {
			if !yield(TrailingZeros(remaining)) {
				return
			}
		}
	}
}

// Submasks returns a reusable lazy sequence of all submasks of mask in
// descending numerical order, including mask and zero. It yields 2^k values
// for k set bits, so callers should limit very large enumerations.
func Submasks[T Word](mask T) iter.Seq[T] {
	return func(yield func(T) bool) {
		for sub := mask; ; sub = (sub - 1) & mask {
			if !yield(sub) || sub == 0 {
				return
			}
		}
	}
}

// NextCombination returns the smallest word strictly greater than x with
// the same number of set bits (Gosper's hack). Zero and the last combination
// of a given cardinality return zero, false.
func NextCombination[T Word](x T) (T, bool) {
	if x == 0 {
		return 0, false
	}
	low := LowestSetBit(x)
	ripple := x + low
	if ripple == 0 {
		return 0, false
	}
	return ripple | (((ripple ^ x) >> 2) / low), true
}

// CombinationMasks returns a reusable lazy sequence of width-bit masks
// containing exactly k set bits, in ascending numerical order. Valid inputs
// are 0 <= k <= width <= Width[T](). Zero-of-zero produces one value (zero).
// Invalid inputs return nil, false. No intermediate collection is allocated.
func CombinationMasks[T Word](width, k int) (iter.Seq[T], bool) {
	if width < 0 || width > Width[T]() || k < 0 || k > width {
		return nil, false
	}
	limit := LowMask[T](width)
	return func(yield func(T) bool) {
		for x := LowMask[T](k); ; {
			if !yield(x) {
				return
			}
			next, ok := NextCombination(x)
			if !ok || next > limit {
				return
			}
			x = next
		}
	}, true
}
