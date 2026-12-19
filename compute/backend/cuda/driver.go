package cuda

import "fmt"

// Private driver boundary; native handles and addresses never escape the
// CUDA provider. A separate context belongs to each successful Open.
type driverAPI interface {
	init() error
	count() (int, error)
	info(ordinal int) (gpuInfo, error)
	create(ordinal int) (uintptr, error)
	destroy(ctx uintptr) error
	alloc(ctx uintptr, size int) (uint64, error)
	free(ctx uintptr, ptr uint64) error
	read(ctx uintptr, ptr uint64, dst []byte) error
	write(ctx uintptr, ptr uint64, src []byte) error
	module(ctx uintptr, image []byte) (uintptr, error)
	launch(ctx, module uintptr, name string, args launchArgs) error
	reduce(ctx, module uintptr, name string, args reductionArgs) error
}

type gpuInfo struct {
	name             string
	capacity         uint64
	major, minor     int
	driverAPIVersion int
}

const driverName = "nvidia"

type launchArgs struct {
	stream           uintptr
	n, ys, xs        int
	y, x             uint64
	alpha, beta      float64
	aux              uint64
	cols, rs, cs     int
	inner, br, bc    int
	offsets, indices uint64
	flags            uint64 // optional final parameter for extended BLAS entries
	f32              bool
}

// DriverError preserves the native CUresult and operation for diagnostics.
type DriverError struct {
	Operation string
	Code      int
	Name      string
}

func (e *DriverError) Error() string {
	return fmt.Sprintf("compute/backend/cuda: %s: %s (%d)", e.Operation, e.Name, e.Code)
}

// streamDriver is optional at the private driver seam; synchronous-only
// test drivers and platforms need not implement native queue operations.
type streamDriver interface {
	syncContext(ctx uintptr) error
	createStream(ctx uintptr) (uintptr, error)
	syncStream(ctx, stream uintptr) error
	destroyStream(ctx, stream uintptr) error
	recordEvent(ctx, stream uintptr) (uintptr, error)
	queryEvent(ctx, event uintptr) (bool, error)
	syncEvent(ctx, event uintptr) error
	destroyEvent(ctx, event uintptr) error
	waitEvent(ctx, stream, event uintptr) error
}

// functionDriver resolves a module's named entries once per opened context.
// Older test drivers can continue to model launch by name.
type functionDriver interface {
	function(ctx, module uintptr, name string) (uintptr, error)
	launchFunction(ctx, fn uintptr, name string, args launchArgs) error
	reduceFunction(ctx, fn uintptr, name string, args reductionArgs) error
}
