package dispatch

import (
	"fmt"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
)

// Resolve validates the request and its key, then returns the first eligible
// candidate in the frozen registry's deterministic order. It never invokes a
// kernel, mutates operands or falls back to another device kind.
func Resolve[F any](r *Registry, op Operation[F], key Key, request Request) (F, error) {
	var zero F
	if r == nil {
		return zero, ErrInvalidRegistry
	}
	if !r.IsFrozen() {
		return zero, ErrNotFrozen
	}
	if op.id == nil {
		return zero, ErrInvalidOperation
	}
	if err := key.Validate(); err != nil {
		return zero, err
	}
	actual, err := request.Key()
	if err != nil {
		return zero, err
	}
	if actual != key {
		return zero, fmt.Errorf("%w: key %+v does not match request %+v", ErrInvalidRequest, key, actual)
	}
	entry := r.ops[op.id.name]
	if entry != nil {
		if entry.id != op.id {
			return zero, fmt.Errorf("%w: %s", ErrOperationConflict, op.id.name)
		}
		for _, c := range entry.buckets[key] {
			if !c.eligible(request) {
				continue
			}
			// This is the only type assertion across the erased registry
			// boundary. The operation token identifies the exact signature.
			fn, ok := c.kernel.(F)
			if !ok {
				return zero, fmt.Errorf("%w: kernel signature for %s", ErrInvalidCandidate, op.id.name)
			}
			return fn, nil
		}
	}
	return zero, fmt.Errorf("%w: %s (%s/%s/%s)", ErrUnsupportedKernel,
		op.id.name, key.Device, key.DType, key.Layout)
}

func (c candidateEntry) eligible(q Request) bool {
	if !c.eligibleDevice(q.Device, q.Deterministic) {
		return false
	}
	if c.supportsVector != nil {
		var local [3]VectorOperand
		ops := local[:0]
		for _, d := range q.Operands {
			if len(d.Shape) != 1 || len(d.Strides) != 1 || d.Layout != descriptor.Strided {
				return false
			}
			ops = append(ops, VectorOperand{DType: d.DType, Length: d.Shape[0], Stride: d.Strides[0]})
		}
		if !c.supportsVector(ops) {
			return false
		}
	}
	return c.supports == nil || c.supports(q)
}
func (c candidateEntry) eligibleDevice(info device.Info, deterministic bool) bool {
	if c.driver != "" && c.driver != info.ID.Driver || deterministic && !c.deterministic {
		return false
	}
	for _, feature := range c.requires {
		if !info.HasFeature(feature) {
			return false
		}
	}
	return true
}
