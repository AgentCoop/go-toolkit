# Numerical descriptors

Hardware-independent metadata, with no storage or runtime ownership.

- DType identifies the scalar representation and byte size. Describing a
  dtype does not imply any kernel supports it. Zero and unknown values are invalid.
- Layout identifies strided, COO, CSR, CSC and BSR storage families. Sparse
  metadata describes logical shape and scalar type; structural arrays, nonzero
  count and BSR block size are not implemented here.
- Shape is a sequence of nonnegative extents. Rank zero means a scalar; a
  zero extent means an empty operand. NumElements counts logical elements.
- Strides are signed element displacements, not bytes. Negative strides can
  reverse a view and zero strides can broadcast. Separate view validation must
  verify the base offset, storage bounds, aliasing and mutability.

Example:

```go
d, err := descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{2, 3})
// d.Strides == []int{3, 1}
t, err := descriptor.NewStrided(descriptor.Float64, descriptor.Shape{3, 2}, []int{1, 3})
// t describes a transposed view of six elements; no storage or data is copied.
```

Constructors validate and copy slices. Descriptor fields are exported and
mutable; Clone detaches metadata when sharing. Treat them as read-only during
dispatch. Validate checks dtype/layout, shape, stride rank, and representable
dense relative offsets. ElementBounds returns inclusive offsets relative to
the view origin (not absolute indexes). StorageSpan includes any gaps in
strided storage; ByteSpan checks scalar-size multiplication. Empty dense
descriptors access no storage; singleton axes need not have canonical strides.
IsContiguous means C order; IsColumnMajor means Fortran order.

Sparse descriptors require no dense strides. COO supports rank >= 1; CSR, CSC
and BSR require rank two. Logical sparse shape may have a product exceeding
int; NumElements reports overflow rather than rejecting sparse metadata itself.
StorageSpan/ByteSpan/ElementBounds return ErrNotStrided for sparse layouts:
actual sparse storage size requires structural metadata.

See the tests for empty and scalar shapes, broadcasts, reversed/transposed
views, overflow, and exhaustive small signed-stride bound checks.
