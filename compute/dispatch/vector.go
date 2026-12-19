package dispatch

import (
	"fmt"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
)

// VectorOperand is a compact descriptor for a rank-one strided operand.
// Passing metadata does not validate residency, aliasing or actual storage.
type VectorOperand struct {
	DType          descriptor.DType
	Length, Stride int
}

func (v VectorOperand) validate() error {
	shape := [1]int{v.Length}
	strides := [1]int{v.Stride}
	d := descriptor.Descriptor{DType: v.DType, Layout: descriptor.Strided, Shape: shape[:], Strides: strides[:]}
	return d.Validate()
}

// ResolveVector avoids materializing descriptor slices for the common
// case of registered kernels without custom Supports predicates. Custom
// predicates receive the same detached descriptor metadata as Resolve.
func ResolveVector[F any](r *Registry, op Operation[F], info device.Info, deterministic bool, operands ...VectorOperand) (F, error) {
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
	if err := info.ID.Validate(); err != nil {
		return zero, fmt.Errorf("%w: %w", ErrInvalidRequest, err)
	}
	if len(operands) == 0 {
		return zero, ErrInvalidRequest
	}
	for i, v := range operands {
		if err := v.validate(); err != nil {
			return zero, fmt.Errorf("%w: operand %d: %w", ErrInvalidRequest, i, err)
		}
	}
	key := Key{Device: info.ID.Kind, DType: operands[0].DType, Layout: descriptor.Strided}
	entry := r.ops[op.id.name]
	if entry != nil {
		if entry.id != op.id {
			return zero, fmt.Errorf("%w: %s", ErrOperationConflict, op.id.name)
		}
		var request *Request
		for _, c := range entry.buckets[key] {
			if !c.eligibleDevice(info, deterministic) {
				continue
			}
			if c.supportsVector != nil && !c.supportsVector(operands) {
				continue
			}
			if c.supports != nil {
				if request == nil {
					request = vectorRequest(info, deterministic, operands)
				}
				if !c.supports(*request) {
					continue
				}
			}
			fn, ok := c.kernel.(F)
			if !ok {
				return zero, fmt.Errorf("%w: kernel signature for %s", ErrInvalidCandidate, op.id.name)
			}
			return fn, nil
		}
	}
	return zero, fmt.Errorf("%w: %s (%s/%s/%s)", ErrUnsupportedKernel, op.id.name, key.Device, key.DType, key.Layout)
}
func vectorRequest(info device.Info, deterministic bool, operands []VectorOperand) *Request {
	// Only the opt-in predicate path needs mutable slices representing
	// rank-one descriptors. They never alias a live view's metadata.
	ds := make([]descriptor.Descriptor, len(operands))
	metadata := make([]int, 2*len(operands))
	for i, v := range operands {
		metadata[2*i], metadata[2*i+1] = v.Length, v.Stride
		ds[i] = descriptor.Descriptor{DType: v.DType, Layout: descriptor.Strided, Shape: metadata[2*i : 2*i+1 : 2*i+1], Strides: metadata[2*i+1 : 2*i+2 : 2*i+2]}
	}
	return &Request{Device: info.Clone(), Operands: ds, Deterministic: deterministic}
}
