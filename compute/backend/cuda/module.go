package cuda

import (
	"errors"
	"fmt"

	"go-toolkit/compute/backend"
)

// ptxVariant describes a complete program with an equivalent entry-point ABI.
// The target capability and minimum driver API are independent requirements.
type ptxVariant struct {
	id                 string
	image              []byte
	minMajor, minMinor int
	minDriverAPI       int
	optimized          bool
}

func (v ptxVariant) compatible(g gpuInfo) bool {
	return g.driverAPIVersion >= v.minDriverAPI &&
		(g.major > v.minMajor || g.major == v.minMajor && g.minor >= v.minMinor)
}

type loadedPTX struct {
	handle uintptr
	id     string
}

// loadModuleLocked JIT loads the first eligible variant, in preference order,
// once per context. Only an explicit compatibility rejection of an optional
// optimized image permits trying the portable image. Invalid PTX, memory,
// context and launch failures are not suppressed. The caller must hold d.mu.
func (d *Device) loadModuleLocked(slot *loadedPTX, variants ...ptxVariant) error {
	if slot.handle != 0 {
		return nil
	}
	var rejected error
	for _, v := range variants {
		if !v.compatible(d.gpu) || d.portableOnly && v.optimized {
			continue
		}
		handle, err := d.api.module(d.handle, v.image)
		if err == nil && handle == 0 {
			err = errors.New("driver returned a null module")
		}
		if err == nil {
			*slot = loadedPTX{handle: handle, id: v.id}
			return nil
		}
		wrapped := fmt.Errorf("loading CUDA %s for %s: %w", v.id, d.info.Name, err)
		if !v.optimized || !isPTXCompatibilityError(err) {
			return errors.Join(rejected, wrapped)
		}
		rejected = errors.Join(rejected, wrapped)
	}
	return errors.Join(rejected, fmt.Errorf("%w: no compatible CUDA module for %s", backend.ErrUnsupportedCapability, d.info.Name))
}

// These CUresult codes indicate that the proposed image cannot execute with
// this driver/GPU. A malformed image or missing JIT compiler is not a reason
// to hide a failure by retrying the same work with another module.
func isPTXCompatibilityError(err error) bool {
	var driverErr *DriverError
	if !errors.As(err, &driverErr) {
		return false
	}
	switch driverErr.Code {
	case 209, 222: // CUDA_ERROR_NO_BINARY_FOR_GPU, CUDA_ERROR_UNSUPPORTED_PTX_VERSION
		return true
	default:
		return false
	}
}
