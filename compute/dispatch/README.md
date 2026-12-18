# Typed kernel dispatch

The package implements operation identity, a mutable-then-frozen registry and
selection of compatible typed kernels. It does not execute kernels, transfer
data, own device handles or depend on the root compute package.

```go
type Kernel func() string
var Op = dispatch.Define[Kernel]("example.operation")

r := dispatch.New()
key := dispatch.Key{Device: device.KindCPU, DType: descriptor.Float64, Layout: descriptor.Strided}
err := dispatch.Register(r, Op, key, dispatch.Candidate[Kernel]{
    ID: "go", Driver: "go", Deterministic: true,
    Kernel: func() string { return "portable CPU" },
})
// Check err.
err = r.Freeze()
// Check err.

d, err := descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{2,3})
// Check err.
request := dispatch.Request{
    Device: device.Info{ID: device.ID{Kind: device.KindCPU, Driver: "go"}},
    Operands: []descriptor.Descriptor{d},
}
fn, err := dispatch.Resolve(r, Op, key, request)
// Check err before invoking fn.
```

Each operation token identifies one function signature and is created without
global registration. Define is intended for static declarations and panics on
invalid names/non-function signatures. The zero token is invalid; copies share
identity. A different token with the same name is a registration or lookup
conflict, even if its function type matches. A candidate ID is unique within
the operation/key bucket. Registration checks signatures and nonnil functions,
and copies the required device features.

Freeze sorts candidates by descending Priority and ascending ID, then atomically
publishes the immutable table. Register and Freeze are serialized; Resolve is
lock-free after the freeze. Registration after Freeze and resolution before
Freeze return errors. There is one checked type assertion at the erased internal
kernel boundary, and no reflective invocation.

Resolution:
1. Validate key and request's device identity and all operand descriptors.
2. Require the key to match the request's primary operand and device kind.
3. Filter candidates by provider driver, required features, deterministic policy
   and optional Supports predicate.
4. Return the first eligible typed function, or ErrUnsupportedKernel.

Candidates with an empty Driver must really be portable across providers of
that device kind. Supports sees all read-only operand metadata, may not mutate
or retain it, and must be side-effect free/concurrency-safe. Deterministic is
opt-in eligibility, not a proof of cross-device bitwise equality. Operator
wrappers remain responsible for actual view residency/ownership, compatible
shapes, dtype semantics, mutability, aliasing and bounds.

The runtime constructs a separate registry per instance, explicitly calls
backend.KernelProvider hooks supplied via Options.WithKernels, then freezes it.
Use exec.Dispatcher() to resolve a kernel, and call it in exec.Run with a
borrowed KernelContext. The runtime rejects hooks that freeze the table.
A registry remains readable after shutdown, but work requires a live execution.
The tested AXPY example in ../dispatch_integration_test.go exercises the complete
path using raw slices. A second test in [../view/integration_test.go](../view/integration_test.go)
exercises typed borrowed vector views and alias/device validation. Production vector operators and CPU kernels are implemented in
[../ops/vector/README.md](../ops/vector/README.md).
