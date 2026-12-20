# Bitwise algorithms

Stateless operations on fixed-width unsigned integer words, including named
unsigned types. No external dependencies, unsafe code, device runtime or
persistent bitset storage. For ordinary bitwise expressions, use Go's
operators directly; for single-width primitive operations, use `math/bits`.
This package supplies a generic API and higher-level algorithms on top of them.

## Organization

| File | Algorithms |
|---|---|
| `word.go` | Generic word operations, popcount, parity, Hamming distance, reversal, rotation, powers of two, overflow-safe alignment |
| `field.go` | Bit masks, individual bits, contiguous field extraction/insertion, noncontiguous bit compression and expansion |
| `iteration.go` | Rank/select, set-bit iteration, submasks and fixed-cardinality mask enumeration |
| `encoding.go` | Gray code conversion, 2D and 3D Morton interleaving |

All word operations accept `uint8`, `uint16`, `uint32`, `uint64`, `uint`,
`uintptr`, and named types with those underlying types. The width of `uint`
and `uintptr` is architecture-dependent. Bit zero is always the
least-significant bit, independent of byte order.

## Words and alignment

```go
import "go-toolkit/algo/bitwise"

type Flags uint16
var f Flags = 0b10110100
n := bitwise.PopCount(f)                  // 4
lowest := bitwise.LowestSetBit(f)          // 0b00000100
rotated := bitwise.RotateLeft(f, -2)       // rotate right within 16 bits
next, ok := bitwise.CeilPowerOfTwo(uint32(1000)) // 1024, true
aligned, ok := bitwise.AlignUp(uint32(1000), 64) // 1024, true
```

| API | Contract |
|---|---|
| `Width[T]()`, `BitLen(x)` | Type width and minimum number of bits required to represent x |
| `PopCount`, `LeadingZeros`, `TrailingZeros` | Count bits; leading and trailing zeros of zero equal the word width |
| `Parity`, `HammingDistance` | Odd parity and number of differing bit positions |
| `Reverse`, `RotateLeft` | Preserve type width; negative rotations rotate right |
| `LowestSetBit`, `HighestSetBit`, `ClearLowestSetBit` | Isolate or clear bit; zero remains zero |
| `IsPowerOfTwo`, `FloorPowerOfTwo`, `CeilPowerOfTwo` | Zero is not a power; floor of zero is zero, ceiling of zero is one; ceiling detects overflow |
| `AlignDown`, `AlignUp` | Alignment must be a nonzero power of two; upward alignment checks overflow |

## Bit fields

For packed binary formats, flags, registers and wire-protocol fields:

```go
// 1011 0110 -> 3-bit field starting at bit 4 -> 011
field, ok := bitwise.Extract(uint8(0b10110110), 4, 3)

// Replace the same field with 001, leaving other bits unchanged.
word, ok := bitwise.Insert(uint8(0b10110110), uint8(1), 4, 3)
// word == 0b10010110
```

`LowMask[T](n)` clamps n to the word boundaries. `RangeMask[T](offset,length)`,
`TestBit`, `SetBit`, `ClearBit`, `ToggleBit`, `Extract` and `Insert` validate
indices/ranges. A field may have zero length at any valid boundary, including
the word width; a zero-length field only accepts a value of zero. Insert
rejects values that do not fit rather than silently truncating them.
Invalid operations return zero (false for a bit value), false.

`Compress(x,mask)` and `Expand(x,mask)` implement portable parallel bit extract
and deposit semantics (PEXT/PDEP) over arbitrary, possibly noncontiguous masks.
Selected positions are processed from low to high.

```text
x:       1101 0110
mask:    1010 1010
packed:  0000 1001   Compress(x, mask)
spread:  1000 0010   Expand(packed, mask)
```

The inverse identities are:
- `Expand(Compress(x, mask), mask) == x & mask`
- `Compress(Expand(x, mask), mask) == x & LowMask[T](PopCount(mask))`

Bits of x outside the relevant positions are discarded. These are portable
software algorithms, not architecture-specific BMI2 assembly.

## Rank, select and enumeration

- `Rank(word, end)` counts set bits in the half-open interval [0,end),
  clamping end to the word boundaries.
- `Select(word, k)` finds the zero-based kth set bit from the least-significant
  end; invalid k returns zero, false.
- `SetBits(word)` yields indices of all set bits in ascending order.
- `Submasks(mask)` yields all subsets of the selected positions in descending
  numerical order, including mask and zero.
- `NextCombination(mask)` returns the next larger word with identical popcount,
  or zero, false if no such word exists (including input zero).
- `CombinationMasks[T](width,k)` yields all k-of-width masks in ascending order;
  invalid dimensions return nil, false, while zero-of-zero yields zero once.

```go
for i := range bitwise.SetBits(uint8(0b10110100)) {
    fmt.Println(i) // 2, 4, 5, 7
}

for subset := range bitwise.Submasks(uint8(0b101)) {
    fmt.Printf("%03b\n", subset) // 101, 100, 001, 000
}

seq, ok := bitwise.CombinationMasks[uint64](4, 2)
if ok {
    for mask := range seq {
        fmt.Printf("%04b\n", mask)
        // 0011, 0101, 0110, 1001, 1010, 1100
    }
}
```

Sequences use Go 1.23's `iter.Seq` and range-over-function API. They are
lazy, reusable, deterministic and support early termination with `break`.
They use constant auxiliary state rather than materializing an exponential
number of masks. An enumeration of 64 selected bits should be bounded by
the caller; it cannot practically be completed.

## Encodings

`GrayEncode` and `GrayDecode` convert between ordinary binary and
binary-reflected Gray codes. Consecutive integer inputs differ by one
bit in Gray representation.

| Integer | Binary | Gray |
|---:|:---:|:---:|
| 0 | 000 | 000 |
| 1 | 001 | 001 |
| 2 | 010 | 011 |
| 3 | 011 | 010 |
| 4 | 100 | 110 |
| 5 | 101 | 111 |
| 6 | 110 | 101 |
| 7 | 111 | 100 |

Morton/Z-order encoding interleaves unsigned coordinate bits; it is useful
for spatial indexing and locality-preserving keys:

```go
key := bitwise.MortonEncode2D(123, 456)
x, y := bitwise.MortonDecode2D(key) // 123, 456

code, ok := bitwise.MortonEncode3D(12, 34, 56)
if ok {
    a, b, c, ok := bitwise.MortonDecode3D(code) // 12, 34, 56, true
    _, _, _, _ = a, b, c, ok
}
```

2D supports all 32 bits of each coordinate. 3D supports 21 bits per coordinate
and rejects larger values or a code with its reserved high bit set. Signed
coordinates, scaling of floating-point coordinates and spatial trees are
outside the package.

## Complexity

Let w be the word width, p the number of set bits in a mask, and k the
desired combination cardinality. Word arithmetic is assumed constant time.

| Algorithm | Time | Auxiliary space |
|---|---|---|
| Word primitives, masks, powers of two, alignment, rank | O(1) | O(1) |
| Select | O(log w) | O(1) |
| Compress / Expand, SetBits | O(p) | O(1) |
| Submasks | O(2^p) total | O(1) |
| NextCombination | O(1) | O(1) |
| CombinationMasks | O(binomial(w,k)) total | O(1) |
| Gray encode / decode | O(1) / O(log w) | O(1) |
| Morton 2D / 3D | O(1) fixed-mask interleaving | O(1) |

All operations work on values without modifying caller storage. The scalar
functions require no heap allocation. No promise of constant-time behavior
for secret data is made; do not use these algorithms as cryptographic
primitives.

## Verification

```sh
go test ./algo/bitwise
go test -race ./algo/bitwise
GOARCH=386 CGO_ENABLED=0 go test ./algo/bitwise
go test ./algo/bitwise -run '^$' -bench . -benchmem
go test ./algo/bitwise -run '^$' -fuzz FuzzCompressExpand -fuzztime 5s
go test ./algo/bitwise -run '^$' -fuzz FuzzEncoding -fuzztime 5s
```

Tests include exhaustive 8-bit checks, full-width and overflow boundaries,
named types, 32/64-bit native widths, reference Morton interleaving,
iterator order and early termination, and round-trip fuzz properties.
