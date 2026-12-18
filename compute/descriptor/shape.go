package descriptor

import (
	"errors"
	"fmt"
	"slices"
)

var (
	// ErrInvalidShape reports a negative dimension or invalid rank for a layout.
	ErrInvalidShape = errors.New("compute/descriptor: invalid shape")

	// ErrOverflow reports arithmetic not representable as a Go int.
	ErrOverflow = errors.New("compute/descriptor: integer overflow")
)

const (
	maxInt = int(^uint(0) >> 1)
	minInt = -maxInt - 1
)

// Shape is the list of logical dimension lengths. Rank zero is a scalar
// (one element); any zero extent makes the logical operand empty.
type Shape []int

// Clone returns a detached copy.
func (s Shape) Clone() Shape { return slices.Clone(s) }

// Rank returns the number of dimensions.
func (s Shape) Rank() int { return len(s) }

// Validate rejects negative extents, without multiplying dimensions.
func (s Shape) Validate() error {
	for i, n := range s {
		if n < 0 {
			return fmt.Errorf("%w: dimension %d = %d", ErrInvalidShape, i, n)
		}
	}
	return nil
}

// NumElements returns the logical element count, with overflow checking.
// All extents are validated even if a zero dimension is present.
func (s Shape) NumElements() (int, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	for _, n := range s {
		if n == 0 {
			return 0, nil
		}
	}
	count := 1
	for _, n := range s {
		if count > maxInt/n {
			return 0, ErrOverflow
		}
		count *= n
	}
	return count, nil
}

// ContiguousStrides returns C-order strides measured in elements, with the
// last dimension varying fastest. An empty operand may still have a
// mathematically unrepresentable stride, in which case ErrOverflow is returned.
func (s Shape) ContiguousStrides() ([]int, error) {
	if _, err := s.NumElements(); err != nil {
		return nil, err
	}
	strides := make([]int, len(s))
	step := 1
	for i := len(s) - 1; i >= 0; i-- {
		strides[i] = step
		// No stride at a preceding axis is needed when i == 0.
		if i == 0 {
			break
		}
		if s[i] != 0 && step > maxInt/s[i] {
			return nil, ErrOverflow
		}
		step *= s[i]
	}
	return strides, nil
}

// checkedExtent multiplies a nonnegative dimension minus one by a signed stride.
func checkedExtent(extent, stride int) (int, error) {
	if extent == 0 || stride == 0 {
		return 0, nil
	}
	if stride > 0 && extent > maxInt/stride || stride < 0 && stride < minInt/extent {
		return 0, ErrOverflow
	}
	return extent * stride, nil
}
