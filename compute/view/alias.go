package view

import (
	"runtime"
	"slices"
	"unsafe"
)

// AliasKind describes the relationship of two borrowed host views.
type AliasKind uint8

const (
	// Disjoint proves no shared element storage. Empty views are disjoint.
	Disjoint AliasKind = iota
	// ExactAlias means identical logical shape and element-to-address mapping.
	ExactAlias
	// MayOverlap conservatively reports intersecting bounds when exact
	// equivalence or disjointness cannot be proven.
	MayOverlap
)

// Alias checks the relationship between arbitrary-rank dense views.
func (v Dense[T]) Alias(other Dense[T]) AliasKind { return alias(v.denseView, other.denseView) }

// Alias checks the relationship between vectors.
func (v Vector[T]) Alias(other Vector[T]) AliasKind { return alias(v.denseView, other.denseView) }

// Alias checks the relationship between matrices.
func (m Matrix[T]) Alias(other Matrix[T]) AliasKind { return alias(m.denseView, other.denseView) }

func alias[T Scalar](a, b denseView[T]) AliasKind {
	if !a.Valid() || !b.Valid() {
		return MayOverlap
	}
	if a.count == 0 || b.count == 0 {
		return Disjoint
	}
	sameOrigin := false
	if a.buffer != nil || b.buffer != nil {
		if a.buffer != b.buffer {
			return Disjoint
		}
		sameOrigin = a.offset == b.offset
	} else {
		sameOrigin = &a.data[a.offset] == &b.data[b.offset]
	}
	if slices.Equal(a.desc.Shape, b.desc.Shape) && sameOrigin {
		exact := true
		for i, n := range a.desc.Shape {
			if n > 1 && a.desc.Strides[i] != b.desc.Strides[i] {
				exact = false
				break
			}
		}
		if exact {
			return ExactAlias
		}
	}
	if a.buffer != nil {
		if a.hi < b.lo || b.hi < a.lo {
			return Disjoint
		}
		if distinctStrideResidues(a, b) {
			return Disjoint
		}
		return MayOverlap
	}
	if !overlapSlices(a.data[a.lo:a.hi+1], b.data[b.lo:b.hi+1]) {
		return Disjoint
	}
	if distinctStrideResidues(a, b) {
		return Disjoint
	}
	return MayOverlap
}

// overlapSlices compares byte intervals of non-empty Go slices, including
// separately sliced portions of the same backing array. unsafe is used only
// to compare addresses of live typed elements, never to reinterpret data,
// create pointers or dereference computed addresses.
func overlapSlices[A, B any](a []A, b []B) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	as := uintptr(unsafe.Pointer(&a[0]))
	ae := uintptr(unsafe.Pointer(&a[len(a)-1])) + unsafe.Sizeof(a[0]) - 1
	bs := uintptr(unsafe.Pointer(&b[0]))
	be := uintptr(unsafe.Pointer(&b[len(b)-1])) + unsafe.Sizeof(b[0]) - 1
	overlap := as <= be && bs <= ae
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return overlap
}

// MaySelfOverlap reports possible internal aliasing. Vector and matrix results
// are exact; higher-rank results are conservative. Use it to reject unsafe
// output views (a scalar Set itself is well-defined even in a broadcast view).
func (v denseView[T]) MaySelfOverlap() bool {
	if !v.Valid() {
		return true
	}
	if v.count <= 1 {
		return false
	}
	// Collect only non-singleton axes. The validated span guarantees their
	// absolute strides and extents are representable for nonempty operands.
	type axis struct{ stride, n int }
	var local [8]axis
	axes := local[:0]
	for i, n := range v.desc.Shape {
		if n <= 1 {
			continue
		}
		s := v.desc.Strides[i]
		if s == 0 {
			return true
		}
		if s < 0 {
			s = -s
		}
		axes = append(axes, axis{s, n})
	}
	switch len(axes) {
	case 0, 1:
		return false
	case 2:
		a, b := axes[0], axes[1]
		g := gcd(a.stride, b.stride)
		// A nonzero collision requires the minimal integer displacement in
		// both axes to fit inside their respective index ranges.
		return a.n-1 >= b.stride/g && b.n-1 >= a.stride/g
	}
	slices.SortFunc(axes, func(a, b axis) int {
		if a.stride < b.stride {
			return -1
		}
		if a.stride > b.stride {
			return 1
		}
		return 0
	})
	span := 1
	for _, a := range axes {
		if a.stride < span {
			return true
		}
		span += (a.n - 1) * a.stride
	}
	return false
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// For rank-one views, differing residues modulo gcd(strides) prove that
// no two logical elements can share an address, even when spans overlap.
// Other cases remain conservatively classified.
func distinctStrideResidues[T Scalar](a, b denseView[T]) bool {
	if len(a.desc.Shape) != 1 || len(b.desc.Shape) != 1 {
		return false
	}
	stride := func(v denseView[T]) int {
		if v.count <= 1 {
			return 0
		}
		s := v.desc.Strides[0]
		if s < 0 {
			return -s
		}
		return s
	}
	g := gcd(stride(a), stride(b))
	if g == 0 {
		return false
	}
	if a.buffer != nil {
		return a.offset%g != b.offset%g
	}
	p, q := uintptr(unsafe.Pointer(&a.data[a.offset])), uintptr(unsafe.Pointer(&b.data[b.offset]))
	size := unsafe.Sizeof(a.data[0])
	var delta uintptr
	if p >= q {
		delta = p - q
	} else {
		delta = q - p
	}
	runtime.KeepAlive(a.data)
	runtime.KeepAlive(b.data)
	return delta%size == 0 && (delta/size)%uintptr(g) != 0
}

// Overlaps reports potential byte overlap between views of different scalar
// types. Unlike Alias, it is deliberately conservative for interleaved views.
func Overlaps[A, B Scalar](a Dense[A], b Dense[B]) bool {
	if !a.Valid() || !b.Valid() {
		return true
	}
	if a.count == 0 || b.count == 0 {
		return false
	}
	if a.buffer != nil || b.buffer != nil {
		if a.buffer == nil || a.buffer != b.buffer {
			return false
		}
		as, bs := DTypeOf[A]().Size(), DTypeOf[B]().Size()
		return a.lo*as < (b.hi+1)*bs && b.lo*bs < (a.hi+1)*as
	}
	return overlapSlices(a.data[a.lo:a.hi+1], b.data[b.lo:b.hi+1])
}
