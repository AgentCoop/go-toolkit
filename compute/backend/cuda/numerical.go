package cuda

import (
	"context"
	_ "embed"
	"encoding/binary"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/convert"
	"go-toolkit/compute/ops/elementwise"
	"go-toolkit/compute/ops/lapack"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/random"
	"go-toolkit/compute/ops/reduction"
	"go-toolkit/compute/ops/scan"
	"go-toolkit/compute/ops/sorting"
	"go-toolkit/compute/ops/sparse"
	"go-toolkit/compute/ops/tensor"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

//go:embed kernels/modules/numerical.ptx
var numericalSource string

const numericalPTX device.Feature = "cuda.numerical_ptx8.8"

var numericalModule = ptxVariant{id: "numerical-ptx88", image: []byte(numericalSource + "\x00"), minMajor: 5, minDriverAPI: 12090}

func numericKey[T view.Scalar](layout descriptor.Layout) dispatch.Key {
	return dispatch.Key{Device: device.KindCUDA, DType: view.DTypeOf[T](), Layout: layout}
}
func numericRegister[F any](r *dispatch.Registry, key dispatch.Key, op dispatch.Operation[F], fn F) error {
	return dispatch.Register(r, op, key, dispatch.Candidate[F]{ID: "cuda-numerical-ptx", Driver: driverName, Requires: []device.Feature{numericalPTX}, Deterministic: true, Kernel: fn})
}
func numericPair[F any](r *dispatch.Registry, key dispatch.Key, op, async dispatch.Operation[F], fn F) error {
	if err := numericRegister(r, key, op, fn); err != nil {
		return err
	}
	return numericRegister(r, key, async, fn)
}

type numericBinding struct {
	v    nativeOperand
	size int
	slot uint8
}

const (
	outSlot uint8 = iota
	inputSlot
	auxSlot
	offsetSlot
	indexSlot
)

func bindNumeric[T view.Scalar](v view.Vector[T], slot uint8) numericBinding {
	return numericBinding{v, view.DTypeOf[T]().Size(), slot}
}

// decodeNumericalStatus preserves the simple checked-error contract while
// allowing multi-status kernels (such as LAPACK) to distinguish failure causes.
func decodeNumericalStatus(checked error, code uint32) error {
	if code == 0 {
		return nil
	}
	if d, ok := checked.(interface{ decodeStatus(uint32) error }); ok {
		return d.decodeStatus(code)
	}
	return checked
}

// runNumerical borrows all storage, validates it under the context lock,
// and launches one compiled entry. Checked operations return only a small
// status value (through stream staging when asynchronous), never numerical operands.
func runNumerical(ctx context.Context, k compute.KernelContext, name string, args launchArgs, checked error, bindings ...numericBinding) error {
	return runNumericalWithCheck(ctx, k, name, "", args, checked, bindings...)
}

// runNumericalWithCheck optionally submits a separate validation entry in the
// same queue before the parallel compute entry. The latter must skip writes
// on a nonzero device status. Both entries share the retained status buffer.
func runNumericalWithCheck(ctx context.Context, k compute.KernelContext, name, preflight string, args launchArgs, checked error, bindings ...numericBinding) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	var s *nativeStream
	if native := k.NativeStream(); native != nil {
		var ok bool
		s, ok = native.(*nativeStream)
		if !ok || s.dev != d {
			return backend.ErrUnsupportedCapability
		}
		if checked != nil {
			s.pruneTransfers()
			limits := d.memoryOptions
			if len(s.staged) > 0 && (len(s.staged) >= limits.MaxPendingTransfers || 4 > limits.MaxPendingTransferBytes-s.pendingBytes) {
				if err := s.Synchronize(); err != nil {
					return err
				}
			}
		}
	}
	var local [5]*buffer
	if len(bindings) > len(local) {
		return memory.ErrInvalidBuffer
	}
	for i, v := range bindings {
		raw, err := k.Buffer(v.v.Buffer())
		if err != nil {
			return err
		}
		b, ok := raw.(*buffer)
		if !ok || b.dev != d {
			return memory.ErrInvalidBuffer
		}
		local[i] = b
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return memory.ErrClosed
	}
	for i, v := range bindings {
		b := local[i]
		if b.closed {
			return memory.ErrClosed
		}
		p := b.ptr + uint64(v.v.Offset()*v.size)
		switch v.slot {
		case outSlot:
			args.y = p
		case inputSlot:
			args.x = p
		case auxSlot:
			args.aux = p
		case offsetSlot:
			args.offsets = p
		case indexSlot:
			args.indices = p
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if args.n == 0 {
		return nil
	}
	if err := d.loadModuleLocked(&d.numericalModule, numericalModule); err != nil {
		return err
	}
	if s != nil {
		args.stream = s.handle
	} else {
		q, err := d.synchronousQueueLocked()
		if err != nil {
			return err
		}
		args.stream = q
	}
	var staged *stagedTransfer
	if checked != nil {
		ptr := &d.numericalStatus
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
		args.aux = *ptr
		if s != nil {
			api, ok := d.api.(transferDriver)
			if !ok {
				return backend.ErrUnsupportedCapability
			}
			pinned, err := d.pinned.acquire(api, d.handle, 4)
			if err != nil {
				return err
			}
			staged = &stagedTransfer{api: api, ctx: d.handle, pinned: pinned, pool: &d.pinned, size: 4}
		}
	}
	var err error
	if preflight != "" {
		checkArgs := args
		checkArgs.n = 1
		err = d.launchLocked(&d.numericalModule, preflight, checkArgs)
	}
	if err == nil {
		err = d.launchLocked(&d.numericalModule, name, args)
	}
	if s == nil {
		err = errors.Join(err, d.waitQueueLocked(args.stream))
	}
	if err != nil {
		if staged != nil {
			err = errors.Join(err, staged.finish(true))
		}
		return err
	}
	if staged != nil {
		// Keep the staging alive until the stream/event proves DMA completion.
		staged.publish = func(data []byte) error {
			return decodeNumericalStatus(checked, binary.LittleEndian.Uint32(data))
		}
		s.staged = append(s.staged, staged)
		s.pendingBytes += 4
		if err := staged.api.copyAsync(d.handle, args.stream, args.aux, staged.pinned, false); err != nil {
			staged.publish = nil
			return err
		}
	} else if checked != nil {
		var status [4]byte
		if err := d.api.read(d.handle, args.aux, status[:]); err != nil {
			return err
		}
		return decodeNumericalStatus(checked, binary.LittleEndian.Uint32(status[:]))
	}
	return nil
}
func registerMath[T realNumber](r *dispatch.Registry, o elementwise.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	for _, item := range []struct {
		name      string
		op, async dispatch.Operation[elementwise.Kernel[T]]
	}{
		{"abs", o.AbsOp, o.AbsAsyncOp}, {"sqrt", o.SqrtOp, o.SqrtAsyncOp}, {"exp", o.ExpOp, o.ExpAsyncOp}, {"log", o.LogOp, o.LogAsyncOp}, {"reciprocal", o.ReciprocalOp, o.ReciprocalAsyncOp}, {"pow", o.PowOp, o.PowAsyncOp}, {"clamp", o.ClampOp, o.ClampAsyncOp},
	} {
		f := elementwise.Kernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], a, b T) error {
			return runNumerical(c, k, item.name+"_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), alpha: float64(a), beta: float64(b), f32: f32}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
		})
		if err := numericPair(r, key, item.op, item.async, f); err != nil {
			return err
		}
	}
	return nil
}
func registerConversion[D, S realNumber](r *dispatch.Registry, o convert.Operations[D, S], name string) error {
	fn := convert.Kernel[D, S](func(c context.Context, k compute.KernelContext, d view.Vector[D], x view.Vector[S]) error {
		return runNumerical(c, k, name, launchArgs{n: d.Len(), ys: d.Stride(), xs: x.Stride(), f32: view.DTypeOf[D]() == descriptor.Float32}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot))
	})
	return numericPair(r, numericKey[D](descriptor.Strided), o.Op, o.AsyncOp, fn)
}
func registerRandom[T realNumber](r *dispatch.Registry, o random.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	for _, item := range []struct {
		name      string
		op, async dispatch.Operation[random.Kernel[T]]
	}{{"uniform", o.UniformOp, o.UniformAsyncOp}, {"normal", o.NormalOp, o.NormalAsyncOp}} {
		fn := random.Kernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], seed uint64) error {
			return runNumerical(c, k, item.name+"_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), offsets: seed, f32: f32}, nil, bindNumeric(d, outSlot))
		})
		if err := numericPair(r, key, item.op, item.async, fn); err != nil {
			return err
		}
	}
	return nil
}
func registerIndexed[T realNumber](r *dispatch.Registry, o vector.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	for _, item := range []struct {
		name    string
		op      dispatch.Operation[vector.IndexedKernel[T]]
		scatter bool
	}{{"gather", o.GatherOp, false}, {"scatter", o.ScatterOp, true}} {
		f := vector.IndexedKernel[T](func(c context.Context, k compute.KernelContext, d, x view.Vector[T], idx view.Vector[int32]) error {
			limit := x.Len()
			if item.scatter {
				limit = d.Len()
			}
			return runNumerical(c, k, item.name+"_"+suffix, launchArgs{n: 1, ys: d.Stride(), xs: x.Stride(), rs: idx.Stride(), inner: idx.Len(), cols: limit, f32: f32}, vector.ErrIndex, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(idx, indexSlot))
		})
		if err := numericRegister(r, key, item.op, f); err != nil {
			return err
		}
	}
	norm := vector.NormalizeKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T]) error {
		return runNumerical(c, k, "normalize_"+suffix, launchArgs{n: 1, ys: x.Stride(), inner: x.Len(), f32: f32}, nil, bindNumeric(x, outSlot))
	})
	return numericPair(r, key, o.NormalizeOp, o.NormalizeAsyncOp, norm)
}
func registerPairReduction[T vector.Number](r *dispatch.Registry, o reduction.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.Strided)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	fn := reduction.DotPairKernel[T](func(c context.Context, k compute.KernelContext, d, x, y, z view.Vector[T]) error {
		return runNumerical(c, k, "dotpair_"+suffix, launchArgs{n: 1, ys: d.Stride(), xs: x.Stride(), rs: y.Stride(), cs: z.Stride(), inner: x.Len(), f32: f32}, nil, bindNumeric(d, outSlot), bindNumeric(x, inputSlot), bindNumeric(y, auxSlot), bindNumeric(z, offsetSlot))
	})
	return numericPair(r, key, o.DotPairOp, o.DotPairAsyncOp, fn)
}
func registerSparseExtra[T realNumber](r *dispatch.Registry, o sparse.Operations[T], suffix string) error {
	key := numericKey[T](descriptor.CSR)
	f32 := view.DTypeOf[T]() == descriptor.Float32
	diagonal := sparse.DiagonalKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], a sparse.CSRMatrix[T]) error {
		off, idx, ok := a.DeviceStructure()
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		v := a.ValuesView()
		return runNumerical(c, k, "diagonal_"+suffix, launchArgs{n: d.Len(), ys: d.Stride(), xs: v.Stride(), f32: f32}, nil, bindNumeric(d, outSlot), bindNumeric(v, inputSlot), bindNumeric(off, offsetSlot), bindNumeric(idx, indexSlot))
	})
	if err := numericPair(r, key, o.DiagonalOp, o.DiagonalAsyncOp, diagonal); err != nil {
		return err
	}
	solve := sparse.SolveKernel[T](func(c context.Context, k compute.KernelContext, x view.Vector[T], a sparse.CSRMatrix[T], tri linalg.Triangle, unit bool) error {
		off, idx, ok := a.DeviceStructure()
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		v := a.ValuesView()
		u := 0
		if unit {
			u = 1
		}
		return runNumerical(c, k, "sparse_trsv_"+suffix, launchArgs{n: 1, ys: x.Stride(), xs: v.Stride(), cols: int(tri), br: u, inner: a.Rows(), f32: f32}, linalg.ErrSingular, bindNumeric(x, outSlot), bindNumeric(v, inputSlot), bindNumeric(off, offsetSlot), bindNumeric(idx, indexSlot))
	})
	return numericRegister(r, key, o.TRSVOp, solve)
}
func registerNumeric(r *dispatch.Registry) error {
	if err := registerTensor(r, tensor.Float32(), "f32"); err != nil {
		return err
	}
	if err := registerTensor(r, tensor.Float64(), "f64"); err != nil {
		return err
	}
	for _, fn := range []func() error{
		func() error { return registerMask(r) },
		func() error { return registerCombination(r, vector.Float32(), "f32") },
		func() error { return registerCombination(r, vector.Float64(), "f64") },
		func() error { return registerCombination(r, vector.Complex64(), "c64") },
		func() error { return registerCombination(r, vector.Complex128(), "c128") },
		func() error { return registerFinite(r, reduction.Float32().Core, "f32") },
		func() error { return registerFinite(r, reduction.Float64().Core, "f64") },
		func() error { return registerFinite(r, reduction.Complex64().Core, "c64") },
		func() error { return registerFinite(r, reduction.Complex128().Core, "c128") },
		func() error { return registerWeighted(r, reduction.Float32().Core, "f32") },
		func() error { return registerWeighted(r, reduction.Float64().Core, "f64") },
		func() error { return registerScan(r, scan.Uint32(), "u32") },
		func() error { return registerScan(r, scan.Uint64(), "u64") },
		func() error { return registerCoreReduction(r, reduction.Float32().Core, "f32") },
		func() error { return registerCoreReduction(r, reduction.Float64().Core, "f64") },
		func() error { return registerCoreReduction(r, reduction.Complex64().Core, "c64") },
		func() error { return registerCoreReduction(r, reduction.Complex128().Core, "c128") },
		func() error { return registerScan(r, scan.Float32(), "f32") },
		func() error { return registerScan(r, scan.Float64(), "f64") },
		func() error { return registerScan(r, scan.Complex64(), "c64") },
		func() error { return registerScan(r, scan.Complex128(), "c128") },
		func() error { return registerScan(r, scan.Int32(), "i32") },
		func() error { return registerScan(r, scan.Int64(), "i64") },
		func() error { return registerSorting(r, sorting.Float32(), "f32") },
		func() error { return registerSorting(r, sorting.Float64(), "f64") },
		func() error { return registerSorting(r, sorting.Int32(), "i32") },
		func() error { return registerSorting(r, sorting.Int64(), "i64") },
		func() error { return registerSorting(r, sorting.Uint32(), "u32") },
		func() error { return registerSorting(r, sorting.Uint64(), "u64") },
		func() error { return registerBasicElementwise(r, elementwise.Float32().BasicOperations, "f32") },
		func() error { return registerExtendedReal(r, elementwise.Float32().ExtendedReal, "f32") },
		func() error { return registerBasicElementwise(r, elementwise.Float64().BasicOperations, "f64") },
		func() error { return registerExtendedReal(r, elementwise.Float64().ExtendedReal, "f64") },
		func() error { return registerBasicElementwise(r, elementwise.Complex64(), "c64") },
		func() error { return registerBasicElementwise(r, elementwise.Complex128(), "c128") },
		func() error { return registerLAPACK(r, lapack.Float32(), "f32") },
		func() error { return registerLAPACK(r, lapack.Float64(), "f64") },
		func() error { return registerLAPACK(r, lapack.Complex64(), "c64") },
		func() error { return registerLAPACK(r, lapack.Complex128(), "c128") },
		func() error { return registerBLAS1(r, vector.Float32(), "f32") },
		func() error { return registerBLAS1(r, vector.Float64(), "f64") },
		func() error { return registerBLAS1(r, vector.Complex64(), "c64") },
		func() error { return registerBLAS1(r, vector.Complex128(), "c128") },

		func() error { return registerLevel3(r, linalg.Float32(), "f32") },
		func() error { return registerLevel3(r, linalg.Float64(), "f64") },
		func() error { return registerLevel3(r, linalg.Complex64(), "c64") },
		func() error { return registerLevel3(r, linalg.Complex128(), "c128") },
		func() error { return registerMath(r, elementwise.Float32(), "f32") }, func() error { return registerMath(r, elementwise.Float64(), "f64") },
		func() error { return registerConversion(r, convert.Float32ToFloat64(), "convert_f32_f64") }, func() error { return registerConversion(r, convert.Float64ToFloat32(), "convert_f64_f32") },
		func() error { return registerRandom(r, random.Float32(), "f32") }, func() error { return registerRandom(r, random.Float64(), "f64") },
		func() error { return registerIndexed(r, vector.Float32(), "f32") }, func() error { return registerIndexed(r, vector.Float64(), "f64") },
		func() error { return registerPairReduction(r, reduction.Float32(), "f32") }, func() error { return registerPairReduction(r, reduction.Float64(), "f64") },
		func() error { return registerPairReduction(r, reduction.Complex64(), "c64") },
		func() error { return registerPairReduction(r, reduction.Complex128(), "c128") },
		func() error { return registerSparseExtra(r, sparse.Float32(), "f32") }, func() error { return registerSparseExtra(r, sparse.Float64(), "f64") },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	return nil
}
