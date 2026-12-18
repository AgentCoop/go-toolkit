package backend

import "go-toolkit/compute/dispatch"

// KernelProvider supplies typed numerical kernel implementations. It is
// independent of Provider so several implementations can target devices
// managed by the same device provider. RegisterKernels is called during
// runtime construction, before the registry is frozen.
type KernelProvider interface {
	RegisterKernels(*dispatch.Registry) error
}

// KernelProviderFunc adapts a registration function to KernelProvider.
type KernelProviderFunc func(*dispatch.Registry) error

// RegisterKernels invokes the registration function.
func (f KernelProviderFunc) RegisterKernels(r *dispatch.Registry) error { return f(r) }
