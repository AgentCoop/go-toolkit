package cuda

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// A by-value parameter block is copied by the native launch call, avoiding
// device allocations/transfers for operand addresses and coefficients.
type combinationArgs struct {
	n         int
	y         uint64
	ys, count int
	x         [vector.MaxCombinationTerms]uint64
	strides   [vector.MaxCombinationTerms]int
	re, im    [vector.MaxCombinationTerms]float64
	stream    uintptr
	valid     uint64
}
type combinationDriver interface {
	functionDriver
	launchCombinationFunction(uintptr, uintptr, string, combinationArgs) error
}

func registerCombination[T vector.Number](r *dispatch.Registry, o vector.Operations[T], suffix string) error {
	f := vector.CombinationKernel[T](func(c context.Context, k compute.KernelContext, d view.Vector[T], xs []view.Vector[T], cs []T) error {
		return runCombination(c, k, "linear_combination_"+suffix, d, xs, cs, nil)
	})
	key := numericKey[T](descriptor.Strided)
	if err := numericPair(r, key, o.LinearCombinationOp, o.LinearCombinationAsyncOp, f); err != nil {
		return err
	}
	g := vector.CheckedCombinationKernel[T](func(c context.Context, k compute.KernelContext, valid view.Vector[int64], d view.Vector[T], xs []view.Vector[T], cs []T) error {
		return runCombination(c, k, "linear_combination_checked_"+suffix, d, xs, cs, &valid)
	})
	return numericRegister(r, key, o.LinearCombinationCheckedAsyncOp, g)
}
func runCombination[T vector.Number](ctx context.Context, k compute.KernelContext, name string, dst view.Vector[T], xs []view.Vector[T], cs []T, valid *view.Vector[int64]) error {
	d, ok := k.Device().(*Device)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	api, ok := d.api.(combinationDriver)
	if !ok {
		return backend.ErrUnsupportedCapability
	}
	var s *nativeStream
	if native := k.NativeStream(); native != nil {
		s, ok = native.(*nativeStream)
		if !ok || s.dev != d {
			return backend.ErrUnsupportedCapability
		}
	}
	var raw [vector.MaxCombinationTerms + 1]*buffer
	size := view.DTypeOf[T]().Size()
	get := func(v view.Vector[T]) (*buffer, error) {
		b, err := k.Buffer(v.Buffer())
		if err != nil {
			return nil, err
		}
		p, ok := b.(*buffer)
		if !ok || p.dev != d {
			return nil, memory.ErrInvalidBuffer
		}
		return p, nil
	}
	var err error
	raw[0], err = get(dst)
	if err != nil {
		return err
	}
	for i, x := range xs {
		raw[i+1], err = get(x)
		if err != nil {
			return err
		}
	}
	var flag *buffer
	if valid != nil {
		b, e := k.Buffer(valid.Buffer())
		if e != nil {
			return e
		}
		flag, ok = b.(*buffer)
		if !ok || flag.dev != d {
			return memory.ErrInvalidBuffer
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return memory.ErrClosed
	}
	for _, b := range raw[:len(xs)+1] {
		if b.closed {
			return memory.ErrClosed
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if dst.Len() == 0 {
		return nil
	}
	if err := d.loadModuleLocked(&d.numericalModule, numericalModule); err != nil {
		return err
	}
	args := combinationArgs{n: dst.Len(), y: raw[0].ptr + uint64(dst.Offset()*size), ys: dst.Stride(), count: len(xs)}
	for i, x := range xs {
		args.x[i] = raw[i+1].ptr + uint64(x.Offset()*size)
		args.strides[i] = x.Stride()
		args.re[i], args.im[i] = coefficientParts(cs[i])
	}
	if flag != nil {
		if flag.closed {
			return memory.ErrClosed
		}
		args.valid = flag.ptr + uint64(valid.Offset()*8)
	}
	if s != nil {
		args.stream = s.handle
	} else {
		args.stream, err = d.synchronousQueueLocked()
		if err != nil {
			return err
		}
	}
	fn, err := d.functionLocked(api, &d.numericalModule, name)
	if err != nil {
		return err
	}
	err = api.launchCombinationFunction(d.handle, fn, name, args)
	if s == nil {
		err = errors.Join(err, d.waitQueueLocked(args.stream))
	}
	return err
}
func coefficientParts[T vector.Number](v T) (float64, float64) {
	switch x := any(v).(type) {
	case float32:
		return float64(x), 0
	case float64:
		return x, 0
	case complex64:
		return float64(real(x)), float64(imag(x))
	case complex128:
		return real(x), imag(x)
	}
	panic("invalid coefficient")
}
