package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

func registerFinite[T vector.Number](r *dispatch.Registry, o reduction.Core[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	name := "fused_finite_" + suffix
	f := reduction.AllFiniteKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) (bool, error) {
		bits, err := runFusedReduction(c, k, name, "fused_finite_merge", launchArgs{inner: x.Len(), xs: x.Stride()}, true, bindNumeric(x, inputSlot))
		return bits == 1, err
	})
	if err := numericRegister(r, key, o.AllFiniteOp, f); err != nil {
		return err
	}
	g := reduction.AllFiniteIntoKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[int64], x view.Vector[T]) error {
		_, err := runFusedReduction(c, k, name, "fused_finite_merge", launchArgs{inner: x.Len(), xs: x.Stride()}, false, bindNumeric(x, inputSlot), bindNumeric(d, outSlot))
		return err
	})
	return numericPair(r, key, o.AllFiniteIntoOp, o.AllFiniteAsyncOp, g)
}
func registerWeighted[T realNumber](r *dispatch.Registry, o reduction.Core[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	name := "fused_weighted_" + suffix
	f := reduction.WeightedErrorKernel[T](func(c context.Context, k compute.KernelContext, a, b, res, atol view.Vector[T], rtol float64) (float64, error) {
		bits, err := runFusedReduction(c, k, name, "fused_weighted_merge", launchArgs{inner: a.Len(), xs: a.Stride(), rs: b.Stride(), cs: res.Stride(), br: atol.Stride(), alpha: rtol}, true, bindNumeric(a, inputSlot), bindNumeric(b, auxSlot), bindNumeric(res, offsetSlot), bindNumeric(atol, indexSlot))
		return math.Float64frombits(bits), err
	})
	if err := numericRegister(r, key, o.WeightedErrorOp, f); err != nil {
		return err
	}
	g := reduction.WeightedErrorIntoKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[float64], a, b, res, atol view.Vector[T], rtol float64) error {
		_, err := runFusedReduction(c, k, name, "fused_weighted_merge", launchArgs{inner: a.Len(), xs: a.Stride(), rs: b.Stride(), cs: res.Stride(), br: atol.Stride(), alpha: rtol}, false, bindNumeric(a, inputSlot), bindNumeric(b, auxSlot), bindNumeric(res, offsetSlot), bindNumeric(atol, indexSlot), bindNumeric(d, outSlot))
		return err
	})
	return numericPair(r, key, o.WeightedErrorIntoOp, o.WeightedErrorAsyncOp, g)
}

// Reduce into the existing per-stream (or synchronous) scratch region. The
// native entries write one eight-byte partial per block and optionally merge.
// Only host-result operations read a scalar; resident forms never transfer.
func runFusedReduction(ctx context.Context, k compute.KernelContext, name, merge string, a launchArgs, host bool, bindings ...numericBinding) (bits uint64, err error) {
	d, ok := k.Device().(*Device)
	if !ok {
		return 0, backend.ErrUnsupportedCapability
	}
	var s *nativeStream
	if native := k.NativeStream(); native != nil {
		s, ok = native.(*nativeStream)
		if !ok || s.dev != d || host {
			return 0, backend.ErrUnsupportedCapability
		}
	}
	var raw [5]*buffer
	if len(bindings) > len(raw) {
		return 0, memory.ErrInvalidBuffer
	}
	for i, v := range bindings {
		b, e := k.Buffer(v.v.Buffer())
		if e != nil {
			return 0, e
		}
		raw[i], ok = b.(*buffer)
		if !ok || raw[i].dev != d {
			return 0, memory.ErrInvalidBuffer
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return 0, memory.ErrClosed
	}
	var result uint64
	for i, v := range bindings {
		b := raw[i]
		if b.closed {
			return 0, memory.ErrClosed
		}
		ptr := b.ptr + uint64(v.v.Offset()*v.size)
		switch v.slot {
		case outSlot:
			result = ptr
		case inputSlot:
			a.x = ptr
		case auxSlot:
			a.aux = ptr
		case offsetSlot:
			a.offsets = ptr
		case indexSlot:
			a.indices = ptr
		}
	}
	if e := ctx.Err(); e != nil {
		return 0, e
	}
	if e := d.loadModuleLocked(&d.numericalModule, numericalModule); e != nil {
		return 0, e
	}
	scratch := &d.reductionWorkspace
	if s != nil {
		scratch = &s.reductionWorkspace
		a.stream = s.handle
	} else {
		a.stream, err = d.synchronousQueueLocked()
		if err != nil {
			return 0, err
		}
	}
	if *scratch == 0 {
		*scratch, err = d.api.alloc(d.handle, reductionWorkspaceBytes+8)
		if err != nil {
			return 0, err
		}
	}
	if host {
		result = *scratch + reductionResultOffset
	}
	blocks := 1
	if a.inner > 0 {
		blocks = min(1+(a.inner-1)/reductionThreads, maxReductionBlocks)
	}
	a.n = blocks * reductionThreads
	a.y = result
	if blocks > 1 {
		a.y = *scratch
	}
	err = d.launchLocked(&d.numericalModule, name, a)
	if err == nil && blocks > 1 {
		err = d.launchLocked(&d.numericalModule, merge, launchArgs{n: reductionThreads, inner: blocks, x: *scratch, y: result, stream: a.stream})
	}
	if s == nil {
		err = errors.Join(err, d.waitQueueLocked(a.stream))
	}
	if err != nil || !host {
		return 0, err
	}
	var rawResult [8]byte
	if err = d.api.read(d.handle, result, rawResult[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(rawResult[:]), nil
}
