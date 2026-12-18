package cuda

import (
	"context"
	"encoding/binary"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/view"
)

func registerTriangular[T realNumber](r *dispatch.Registry, o linalg.Operations[T], key dispatch.Key, suffix string) error {
	trsv := linalg.TRSVKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a view.Matrix[T], triangle linalg.Triangle, unit bool) error {
		return runTriangular(c, k, x, a, 1, x.Stride(), 0, triangle, unit, suffix)
	})
	for _, op := range []dispatch.Operation[linalg.TRSVKernel[T]]{o.TRSVOp, o.TRSVAsyncOp} {
		if err := register(r, op, key, trsv); err != nil {
			return err
		}
	}
	trsm := linalg.TRSMKernel[T](func(c context.Context, k compute.KernelContext, x, a view.Matrix[T], triangle linalg.Triangle, unit bool) error {
		return runTriangular(c, k, x, a, x.Cols(), x.RowStride(), x.ColStride(), triangle, unit, suffix)
	})
	for _, op := range []dispatch.Operation[linalg.TRSMKernel[T]]{o.TRSMOp, o.TRSMAsyncOp} {
		if err := register(r, op, key, trsm); err != nil {
			return err
		}
	}
	return nil
}
func runTriangular[T realNumber](ctx context.Context, k compute.KernelContext, x nativeOperand, a view.Matrix[T], rhs, rs, cs int, triangle linalg.Triangle, unit bool, suffix string) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	xr, err := k.Buffer(x.Buffer())
	if err != nil {
		return err
	}
	ar, err := k.Buffer(a.Buffer())
	if err != nil {
		return err
	}
	xb, xok := xr.(*buffer)
	ab, aok := ar.(*buffer)
	if !xok || !aok || xb.dev != d || ab.dev != d {
		return memory.ErrInvalidBuffer
	}
	var s *nativeStream
	if native := k.NativeStream(); native != nil {
		var ok bool
		s, ok = native.(*nativeStream)
		if !ok || s.dev != d {
			return backend.ErrUnsupportedCapability
		}
		if !unit {
			s.pruneTransfers()
			limits := d.memoryOptions
			if len(s.staged) > 0 && (len(s.staged) >= limits.MaxPendingTransfers || 4 > limits.MaxPendingTransferBytes-s.pendingBytes) {
				if err := s.Synchronize(); err != nil {
					return err
				}
			}
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || xb.closed || ab.closed {
		return memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if a.Rows() == 0 || rhs == 0 {
		return nil
	}
	if err := d.loadModuleLocked(&d.vectorModule, portableVector); err != nil {
		return err
	}
	var q uintptr
	if s != nil {
		q = s.handle
	} else {
		q, err = d.synchronousQueueLocked()
		if err != nil {
			return err
		}
	}
	size := view.DTypeOf[T]().Size()
	ap := ab.ptr + uint64(a.Offset()*size)
	var statusPtr uint64
	if !unit {
		ptr := &d.triangularStatus
		if s != nil {
			ptr = &s.triangularStatus
		}
		if *ptr == 0 {
			p, err := d.api.alloc(d.handle, 4)
			if err != nil {
				return err
			}
			*ptr = p
		}
		statusPtr = *ptr
		check := launchArgs{stream: q, n: 1, y: statusPtr, x: ap, xs: a.RowStride(), rs: a.ColStride(), cols: a.Rows(), f32: size == 4}
		launchErr := d.launchLocked(&d.vectorModule, "tri_check_"+suffix, check)
		if s == nil {
			if err := errors.Join(launchErr, d.waitQueueLocked(q)); err != nil {
				return err
			}
			var status [4]byte
			if err := d.api.read(d.handle, statusPtr, status[:]); err != nil {
				return err
			}
			if binary.LittleEndian.Uint32(status[:]) != 0 {
				return linalg.ErrSingular
			}
		} else if launchErr != nil {
			return launchErr
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	unitFlag := 0
	if unit {
		unitFlag = 1
	}
	solve := launchArgs{stream: q, n: rhs, y: xb.ptr + uint64(x.Offset()*size), ys: rs, cs: cs, x: ap, xs: a.RowStride(), rs: a.ColStride(), cols: a.Rows(), inner: int(triangle), br: unitFlag, aux: statusPtr, f32: size == 4}
	launchErr := d.launchLocked(&d.vectorModule, "tri_solve_"+suffix, solve)
	if s == nil {
		return errors.Join(launchErr, d.waitQueueLocked(q))
	}
	if launchErr != nil || unit {
		return launchErr
	}
	// The status copy is ordered after the solve and before workspace reuse.
	// Host observers publish the error through the same staging lifecycle
	// used for asynchronous downloads.
	api, ok := d.api.(transferDriver)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	pinned, err := d.pinned.acquire(api, d.handle, 4)
	if err != nil {
		return err
	}
	t := &stagedTransfer{api: api, ctx: d.handle, pinned: pinned, pool: &d.pinned, size: 4, publish: func(data []byte) error {
		if binary.LittleEndian.Uint32(data) != 0 {
			return linalg.ErrSingular
		}
		return nil
	}}
	s.staged = append(s.staged, t)
	s.pendingBytes += 4
	if err := api.copyAsync(d.handle, q, statusPtr, pinned, false); err != nil {
		t.publish = nil
		return err
	}
	return nil
}
