package cuda

import (
	"context"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

//go:generate python3 kernels/generate_reduction.py
//go:embed kernels/reduction.ptx
var reductionSource string

//go:embed kernels/reduction_warp.ptx
var warpReductionSource string

var (
	reductionImage     = []byte(reductionSource + "\x00")
	warpReductionImage = []byte(warpReductionSource + "\x00")
	portableReduction  = ptxVariant{id: "reduction-ptx60", image: reductionImage, minMajor: minVectorComputeMajor, minDriverAPI: minPortableDriverAPI}
	warpReduction      = ptxVariant{id: "reduction-warp-ptx70", image: warpReductionImage, minMajor: 6, minDriverAPI: 11000, optimized: true}
)

// warpReductionPTX advertises eligibility, not that the module has loaded.
const warpReductionPTX device.Feature = "cuda.reduction_warp_ptx7"

const (
	reductionThreads   = 256
	maxReductionBlocks = 1024
	// Partials are at the beginning, followed by a disjoint final scalar.
	reductionResultOffset   = maxReductionBlocks * 8
	reductionWorkspaceBytes = reductionResultOffset + 8
)

type reductionArgs struct {
	stream    uintptr
	n, xs, ys int
	x, y, out uint64
	scale     float64
	blocks    int
}

type reductionKind uint8

const (
	reduceDot reductionKind = iota
	reduceNorm1
	reduceNorm2
	reduceNormInf
	reduceSum
)

func registerReductions[T realNumber](r *dispatch.Registry, key dispatch.Key, o vector.Operations[T], suffix string) error {
	dot := vector.DotKernel[T](func(ctx context.Context, k compute.KernelContext, x, y view.Vector[T]) (T, error) {
		v, err := runReduction(ctx, k, x, y, reduceDot, suffix)
		return T(v), err
	})
	if err := register(r, o.DotOp, key, dot); err != nil {
		return err
	}
	// Conjugation is an identity for real scalars.
	if err := register(r, o.DotConjOp, key, dot); err != nil {
		return err
	}
	norm := func(kind reductionKind) vector.NormKernel[T] {
		return func(ctx context.Context, k compute.KernelContext, x view.Vector[T]) (float64, error) {
			return runReduction(ctx, k, x, x, kind, suffix)
		}
	}
	if err := register(r, o.Norm1Op, key, norm(reduceNorm1)); err != nil {
		return err
	}
	if err := register(r, o.Norm2Op, key, norm(reduceNorm2)); err != nil {
		return err
	}
	if err := register(r, o.NormInfOp, key, norm(reduceNormInf)); err != nil {
		return err
	}
	return registerScalarReductions(r, o, key, suffix)
}

// runReduction borrows both inputs under the runtime lease and serializes
// access to the CUDA context and its reusable private scratch allocation.
// Norms accumulate in float64 (including FP32 input). Real Dot uses the input
// precision. The fixed tree is deterministic but its association differs
// from the serial CPU loop.
func runReduction[T realNumber](ctx context.Context, k compute.KernelContext, x, y view.Vector[T], kind reductionKind, suffix string) (float64, error) {
	d, ok := k.Device().(*Device)
	if !ok {
		return 0, backend.ErrUnsupportedCapability
	}
	rawX, err := k.Buffer(x.Buffer())
	if err != nil {
		return 0, err
	}
	rawY, err := k.Buffer(y.Buffer())
	if err != nil {
		return 0, err
	}
	xb, xOK := rawX.(*buffer)
	yb, yOK := rawY.(*buffer)
	if !xOK || !yOK || xb.dev != d || yb.dev != d {
		return 0, memory.ErrInvalidBuffer
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || xb.closed || yb.closed {
		return 0, memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if x.Len() == 0 {
		return 0, nil
	}
	if !d.info.HasFeature(vectorPTX) {
		return 0, fmt.Errorf("%w: compute capability %d.0+ and CUDA driver API 9.0+ required", backend.ErrUnsupportedCapability, minVectorComputeMajor)
	}
	if err := d.loadModuleLocked(&d.reductionModule, warpReduction, portableReduction); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if d.reductionWorkspace == 0 {
		ptr, err := d.api.alloc(d.handle, reductionWorkspaceBytes)
		if err != nil {
			return 0, err
		}
		// Context owns this allocation until Close, not a public Buffer.
		d.reductionWorkspace = ptr
	}
	queue, err := d.synchronousQueueLocked()
	if err != nil {
		return 0, err
	}
	size := view.DTypeOf[T]().Size()
	a := reductionArgs{stream: queue,
		n: x.Len(), xs: x.Stride(), ys: y.Stride(),
		x: xb.ptr + uint64(x.Offset()*size), y: yb.ptr + uint64(y.Offset()*size),
	}
	switch kind {
	case reduceSum:
		return d.reduceLocked(ctx, "sum_"+suffix, "sum_"+suffix, a, size)
	case reduceDot:
		return d.reduceLocked(ctx, "dot_"+suffix, "sum_"+suffix, a, size)
	case reduceNorm1:
		return d.reduceLocked(ctx, "abs_sum_"+suffix, "sum_f64", a, 8)
	case reduceNormInf:
		return d.reduceLocked(ctx, "abs_max_"+suffix, "abs_max_f64", a, 8)
	case reduceNorm2:
		// Two-pass normalized sum of squares. Detect NaN (even with Inf),
		// Inf and all-zero data before division. Scaling before squaring
		// avoids spurious over/underflow, including subnormal FP64 values.
		scale, err := d.reduceLocked(ctx, "abs_max_"+suffix, "abs_max_f64", a, 8)
		if err != nil {
			return 0, err
		}
		if scale == 0 || math.IsNaN(scale) || math.IsInf(scale, 1) {
			return scale, nil
		}
		a.scale = scale
		sum, err := d.reduceLocked(ctx, "scaled_square_"+suffix, "sum_f64", a, 8)
		if err != nil {
			return 0, err
		}
		return scale * math.Sqrt(sum), nil
	default:
		return 0, backend.ErrUnsupportedCapability
	}
}

// reduceLocked launches a bounded grid writing one partial per block and,
// if necessary, one final block reading those partials. Only the final scalar
// crosses the PCIe boundary. Scratch is never aliased with an input view.
func (d *Device) reduceLocked(ctx context.Context, first, final string, a reductionArgs, size int) (value float64, err error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	a.blocks = min(1+(a.n-1)/reductionThreads, maxReductionBlocks)
	result := d.reductionWorkspace + reductionResultOffset
	a.out = d.reductionWorkspace
	if a.blocks == 1 {
		a.out = result
	}
	// Even cancellation or a failed later pass cannot return while a previously
	// accepted launch may still be using the synchronous workspace.
	pending := a.stream != 0
	defer func() {
		if pending {
			err = errors.Join(err, d.waitQueueLocked(a.stream))
		}
	}()
	if err := d.reduceKernelLocked(&d.reductionModule, first, a); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if a.blocks > 1 {
		merge := reductionArgs{stream: a.stream, n: a.blocks, xs: 1, x: d.reductionWorkspace, out: result, blocks: 1}
		if err := d.reduceKernelLocked(&d.reductionModule, final, merge); err != nil {
			return 0, err
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
	}
	if err := d.waitQueueLocked(a.stream); err != nil {
		return 0, err
	}
	pending = false
	var raw [8]byte
	if err := d.api.read(d.handle, result, raw[:size]); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if size == 4 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[:4]))), nil
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(raw[:])), nil
}
