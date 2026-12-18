package cuda

import (
	"fmt"
	"go-toolkit/compute/device"
)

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
}

type gpuInfo struct {
	name         string
	capacity     uint64
	major, minor int
}

const driverName = "nvidia"
const sm61 device.Feature = "cuda.sm61"

type launchArgs struct {
	n, ys, xs int
	y, x      uint64
	alpha     float64
	f32       bool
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
