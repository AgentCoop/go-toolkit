package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func registerExtrema[T realNumber](r *dispatch.Registry, o vector.Operations[T], key dispatch.Key, suffix string) error {
	makeKernel := func(kind string) vector.ExtremaKernel[T] {
		return func(c context.Context, k compute.KernelContext, x view.Vector[T]) (T, int, error) {
			v, i, err := runExtrema(c, k, x, kind, suffix)
			return T(v), i, err
		}
	}
	if err := register(r, o.MinOp, key, makeKernel("minimum")); err != nil {
		return err
	}
	return register(r, o.MaxOp, key, makeKernel("maximum"))
}
func runExtrema[T realNumber](ctx context.Context, k compute.KernelContext, x view.Vector[T], kind, suffix string) (v float64, index int, err error) {
	d, ok := k.Device().(*Device)
	if !ok {
		return 0, 0, backend.ErrUnsupportedCapability
	}
	raw, err := k.Buffer(x.Buffer())
	if err != nil {
		return 0, 0, err
	}
	b, ok := raw.(*buffer)
	if !ok || b.dev != d {
		return 0, 0, memory.ErrInvalidBuffer
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || b.closed {
		return 0, 0, memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	if x.Len() == 0 {
		return 0, 0, vector.ErrEmptyReduction
	}
	if err := d.loadModuleLocked(&d.reductionModule, warpReduction, portableReduction); err != nil {
		return 0, 0, err
	}
	const resultOffset = maxReductionBlocks * 16
	if d.extremaWorkspace == 0 {
		p, err := d.api.alloc(d.handle, resultOffset+16)
		if err != nil {
			return 0, 0, err
		}
		d.extremaWorkspace = p
	}
	q, err := d.synchronousQueueLocked()
	if err != nil {
		return 0, 0, err
	}
	pending := q != 0
	defer func() {
		if pending {
			err = errors.Join(err, d.waitQueueLocked(q))
		}
	}()
	blocks := min(1+(x.Len()-1)/reductionThreads, maxReductionBlocks)
	result := d.extremaWorkspace + resultOffset
	out := d.extremaWorkspace
	if blocks == 1 {
		out = result
	}
	a := reductionArgs{stream: q, n: x.Len(), xs: x.Stride(), x: b.ptr + uint64(x.Offset()*view.DTypeOf[T]().Size()), out: out, blocks: blocks}
	if err := d.reduceKernelLocked(&d.reductionModule, kind+"_"+suffix, a); err != nil {
		return 0, 0, err
	}
	if blocks > 1 {
		if err := ctx.Err(); err != nil {
			return 0, 0, err
		}
		a = reductionArgs{stream: q, n: blocks, x: d.extremaWorkspace, out: result, blocks: 1}
		if err := d.reduceKernelLocked(&d.reductionModule, kind+"_merge", a); err != nil {
			return 0, 0, err
		}
	}
	if err := d.waitQueueLocked(q); err != nil {
		return 0, 0, err
	}
	pending = false
	var data [16]byte
	if err := d.api.read(d.handle, result, data[:]); err != nil {
		return 0, 0, err
	}
	i := binary.LittleEndian.Uint64(data[8:])
	if i >= uint64(x.Len()) {
		return 0, 0, memory.ErrBounds
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(data[:8])), int(i), ctx.Err()
}
