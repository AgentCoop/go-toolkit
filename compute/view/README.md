# Borrowed numerical views

This package connects descriptors to CPU Go slices or owned device buffers. A view is a typed,
non-owning description of storage plus the exact opened compute.Device identity.
It is not a storage allocator, tensor engine, numerical operator or device
transfer mechanism.

## Dense API

```go
v, err := view.NewVector(dev, []float64{1, 2, 3})
m, err := view.NewMatrix(dev, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
t := m.Transpose()                    // 3 x 2, no element copy
col, err := m.Col(1)                  // strided vector
s, err := v.SliceStep(0, v.Len(), 2)   // stride 2
r, err := s.Reverse()                 // negative stride
```

All error-returning calls must be checked. Dense[T] supports arbitrary rank,
including scalars and empty shapes. NewDense constructs C-order metadata;
NewStrided and FromDescriptor bind explicit element strides and logical
origin. NewStridedVector/NewStridedMatrix expose fixed-rank constructors.
Named scalar types are supported; int/uint map to the host bit width.

Constructors validate the exact opened runtime handle (not just device.ID),
dtype, layout, logical metadata, and the complete reachable storage interval.
Storage is borrowed with capacity clamped to its length. Metadata is detached;
Descriptor(), Shape(), and Strides() return snapshots. View values are copyable;
copies share data and immutable internal metadata. The zero value is invalid.

Host indexing with At/Set follows Go slice-style panic semantics (ErrIndex on
an invalid index). Native device views reject direct host access. Constructors and transformations report errors. Slicing,
permutation, transpose, row/column extraction, reversal and contiguous reshape
do not copy numerical elements. Slice uses half-open ranges and a positive
step; use Reverse for negative stride. Steps/origins irrelevant to empty or
singleton results need not be canonical. Reshape requires C-order contiguity
and identical logical element count.

HostStorage returns the entire borrowed backing slice plus its logical
origin; a kernel must respect shape and strides, not mutate out-of-view
elements. ContiguousData returns exactly the logical C-order data with
capacity clamped, or false for noncontiguous, device-backed or invalid views.

ValidateFor(exec) checks exact device identity and runtime liveness before
execution. Host memory is Go-owned and remains accessible after shutdown, but
cannot be used for execution on the closed runtime. Device storage is also
invalidated when the owning buffer is closed. Asynchronous leases remain
future work.

## Aliasing and outputs

Alias compares the actual host backing addresses even if views come from
independently sliced portions of one array. ExactAlias requires the same
nonempty logical element-to-address mapping (singleton strides are ignored).
Disjoint proves separation. MayOverlap is conservative when byte intervals
intersect; interleaved but disjoint strided views may still produce MayOverlap.
An empty initialized view is disjoint. Unsafe is used only for comparing
addresses of live typed Go slice elements, never reinterpreting their contents
or creating/dereferencing computed pointers.

MaySelfOverlap identifies aliased logical elements exactly for vectors and
matrices, and conservatively for rank >= 3. A zero-stride broadcast is a
valid input but normally not a safe numerical output. At/Set operate on
individual positions; a write to an aliased position modifies its shared
element. Operators should reject self-overlapping outputs and incompatible
partial aliases according to their own contract. For example, AXPY may accept
ExactAlias but reject MayOverlap. Concurrent access to shared mutable storage
requires caller synchronization.

## Sparse host views

```go
csr, err := view.NewCSR(dev, 2, 3,
    []int{0, 2, 3},
    []int{0, 2, 1},
    []float64{10, 20, 30},
)
csc := csr.Transpose()
indices, values, err := csr.Row(0)
```

COO[T,I], CSR[T,I] and CSC[T,I] are two-dimensional typed sparse views.
T is the scalar type; I is a supported signed/unsigned host index type. Index
conversion rejects values outside the nonnegative int range. COO allows
unsorted coordinates and duplicate entries for assembly. CSR/CSC require
canonical strictly increasing indices per row/column, with monotone offsets
starting at zero and ending at the stored entry count. Constructors validate
dimensions, lengths, index bounds and potential overlap of structural arrays
with mutable value storage.

Sparse numerical values remain mutable (Values). Structural arrays returned
by RowIndices/ColIndices/Offsets/Indices and Row/Col segments are borrowed
read-only **by contract** because Go slices cannot enforce read-only access;
do not change them while any associated view exists. Construct a new view
when structural data changes. ValidateStructure explicitly rechecks a view
when needed; ValidateFor deliberately does not re-scan structure every time.
NNZ counts stored entries, including explicitly stored zero and duplicate
COO entries. Transpose swaps COO coordinates or reinterprets CSR as CSC and
vice versa without copying structural or numerical arrays.

BSR is a descriptor layout only; BSR views, sparse structural conversions and
factorization kernels remain future work.

The package tests cover checked construction, indexing and transformations,
scalar/empty/negative stride cases, aliasing across subslices, exhaustive small
matrix self-overlap checks, sparse structure, exact device binding and a typed
AXPY call through the runtime dispatcher. That AXPY wrapper is test-only; production vector operations are implemented
in [../ops/vector/README.md](../ops/vector/README.md).

## Owned device storage

Dense, Vector and Matrix can also borrow a runtime-owned compute.Buffer using
FromBuffer or NewBufferVector. Metadata transformations preserve the buffer;
HostStorage, At and Set panic with ErrHostAccess for native device storage,
and ContiguousData returns false. Use compute/ops/transfer for explicit host
upload/download. Closing the allocation invalidates execution through all such
views. Sparse views remain host-only.
