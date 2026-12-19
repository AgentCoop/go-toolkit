package compute

import "go-toolkit/compute/dispatch"

// ErrUnsupportedKernel reports that no compatible kernel is registered for
// the requested operation on the selected execution. It is the same error
// as dispatch.ErrUnsupportedKernel; application code need not import dispatch.
var ErrUnsupportedKernel = dispatch.ErrUnsupportedKernel

// ResolveVector selects a typed kernel using immutable execution metadata.
// It is intended for operation implementations and trusted kernel providers;
// algorithms should use typed numerical operations instead.
// Detached metadata is created by dispatch only for custom predicates.
func ResolveVector[F any](e *Execution, op dispatch.Operation[F], operands ...dispatch.VectorOperand) (F, error) {
	if e == nil || e.device == nil {
		var zero F
		return zero, ErrInvalidExecution
	}
	return dispatch.ResolveVector(e.Dispatcher(), op, e.device.info, e.options.Deterministic, operands...)
}
