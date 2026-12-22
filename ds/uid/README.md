# uid

Reusable identifier primitives, extracted from mesh-master's UID package and
extended for the typed functional options used by go-toolkit.

## Choosing the primitive

| Type | Semantics | Typical application |
| --- | --- | --- |
| Sequence | Atomic bounded sequence; wraps by default | Packet sequence numbers |
| Allocator | Unique nonzero IDs among active allocations | Streams, channels, handles |
| Lease | ID plus allocation generation, scoped to its pool | Asynchronous resource ownership |
| UUID | 128-bit random or timestamped identifier | Persistent and distributed objects |

Import `go-toolkit/ds/uid`. All pool and sequence operations are concurrency-safe
on a constructed instance; these instances must not be copied. Zero is reserved
as a sentinel in integer APIs.

## Sequence

```go
type PacketID uint32

seq := uid.NewCounter[PacketID](
    uid.CounterOptions{}.WithRange(1, 65535),
)
id := seq.Next()        // 1
last := seq.Advance(4)  // 5
value := seq.Value()    // 5
_ = id
_ = last
_ = value
```

WithInitialValue sets the last issued value (zero = unstarted). WithRandSeed
chooses a nonzero starting value. Next and Advance wrap atomically; Value may
be zero before the first issuance only. TryNext and TryAdvance return
ErrCounterExhausted instead of wrapping, without changing the state on failure.
Do not mix wrapping and non-wrapping calls when lifetime uniqueness is required.
No counter tracks which IDs are still in use.

## Allocator

```go
type StreamID uint16
options := uid.PoolOptions[StreamID]{}

streams := uid.NewPool[StreamID](
    options.WithRange(1, 65535),
    options.WithStrategy(uid.RoundRobin),
)
lease, err := streams.AcquireLease()
if err != nil {
    // Handle allocation failure.
    return
}
defer streams.ReleaseLease(lease)
streamID := lease.ID
_ = streamID
```

Allocation ordering:

- Random (default): unbiased uniform selection among currently free IDs.
  Intended for ID allocation, not credentials or secrets.
- Sequential: select the lowest available ID.
- RoundRobin: select the next free ID at or after the allocation cursor;
  wrap when needed. Explicit reservations do not advance the cursor.

ReuseReleased (the default) returns released IDs to the free set.
RetireReleased permanently removes released IDs from the current pool. Retired
IDs do not consume per-ID entries in the active map.

| API | Description |
| --- | --- |
| Acquire / Reserve / Release | Legacy numeric ID operations |
| AcquireLease / ReserveLease / ReleaseLease / ContainsLease | Exact allocation lifetime operations |
| AcquireContext / AcquireLeaseContext | Wait for availability or context cancellation; no FIFO guarantee |
| AcquireN / ReserveN / ReleaseN | All-or-nothing numeric batches; duplicate explicit IDs are rejected |
| Contains / IsRetired / Available | Membership and availability |
| Size / Capacity / Snapshot / AllocatedIDs | Consistent statistics and detached sorted allocation list |

The checked constructors return configuration errors. The convenience
constructors panic on invalid configuration as the original pool did.
Generation exhaustion is reported rather than silently wrapping.

### Delayed packets and stale releases

Leases prevent a late local release of stream 42 from freeing a *different*
stream 42 that has since been allocated from the same pool. Release by numeric
ID alone does not provide that protection.

For a network protocol, a local lease does not automatically distinguish
delayed packets on the wire. Carry a session/stream incarnation in the
protocol, postpone reuse until old packets have expired, or use RetireReleased
within a connection/session and establish a new session before exhaustion.
Generations and retirement are in-memory and reset with a newly constructed
allocator; they are not persistent or globally unique.

### Sparse allocator internals

Available ranges are represented by a randomized balanced interval search tree.
Each node stores a subtree free cardinality; selecting a uniformly random rank
therefore selects uniformly over every available ID, not over intervals.
Acquisition splits free intervals and release coalesces adjacent intervals.
Sequential and round-robin selection share the same structure. A map records
active IDs and their allocation generations.

For k free intervals and a active IDs, ordinary operations take expected
O(log(k+1)) tree time plus expected O(1) map access, and live entries occupy
O(k+a) memory. This trades the old sparse permutation's expected O(1) operations
for coalescing storage and ordered allocation. Maps may retain their historical
peak capacity while nonempty. The full range 1..MaxUint64 requires just one
interval initially. No dense array or bitmap is needed.

## UUID

```go
random, err := uid.NewUUIDv4()
if err != nil { return }

ordered, err := uid.NewUUIDv7(time.Now())
if err != nil { return }

parsed, err := uid.ParseUUID(ordered.String())
if err != nil { return }
stamp, ok := parsed.Timestamp()
_, _, _ = random, stamp, ok
```

UUIDv4 uses crypto/rand; UUIDv7 uses a 48-bit Unix millisecond timestamp and
74 random bits. Both implement RFC 9562 version and variant bits. UUIDv7 orders
by timestamp between milliseconds, but generation order is not guaranteed within
the same millisecond or when the wall clock moves backwards.

UUID supports fixed-width Hex, canonical String, comparisons, byte conversion,
text/JSON and binary encoding. The legacy TimestampedConstructor{}.New()
convenience method now creates a real UUIDv7. SetMSBMask and HasMSBMask preserve
their bitwise behavior for raw IDs, but modifying a UUID's high word may
invalidate its timestamp or version.

## Migration notes

- Use import path go-toolkit/ds/uid instead of mesh-master/core/pkg/uid.
- Named unsigned types (and uint/uintptr) are supported.
- Existing NewPool/NewCounter call syntax and their narrow interfaces work;
  constructors now return concrete pointers with extended APIs. Option types
  are toolkit's typed funcopt.Option rather than the old untyped funcopt.Option.
- UUID retains Hi/Lo, basic comparisons and byte conversion without embedding
  an unrelated 128-bit arithmetic type. String now returns canonical hyphenated
  UUIDs; Hex gives the fixed-width compact form. Existing custom UUID wire
  formats are not automatically compatible with UUIDv7.

## Verification

```sh
go test ./ds/uid
go test -race ./ds/uid
go vet ./ds/uid
go test -bench=. -benchmem ./ds/uid
```
