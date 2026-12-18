package descriptor

import (
	"errors"
	"fmt"
)

// Layout identifies the storage family. Strided describes dense (including
// non-contiguous and broadcast) views. Sparse layouts describe logical
// metadata only; index arrays, nonzero count and block size belong in views.
type Layout uint8

const (
	Strided Layout = iota + 1
	COO
	CSR
	CSC
	BSR
)

// ErrInvalidLayout reports an unknown or incompatible storage layout.
var ErrInvalidLayout = errors.New("compute/descriptor: invalid layout")

// Valid reports whether the layout is recognized.
func (l Layout) Valid() bool { return l >= Strided && l <= BSR }

// IsSparse reports whether l is a sparse storage family.
func (l Layout) IsSparse() bool { return l >= COO && l <= BSR }

// String returns the layout's diagnostic name.
func (l Layout) String() string {
	switch l {
	case Strided:
		return "strided"
	case COO:
		return "coo"
	case CSR:
		return "csr"
	case CSC:
		return "csc"
	case BSR:
		return "bsr"
	default:
		return fmt.Sprintf("layout(%d)", uint8(l))
	}
}
