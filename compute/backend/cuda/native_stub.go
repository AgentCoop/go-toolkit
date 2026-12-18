//go:build !linux || !amd64 || !cgo

package cuda

import "errors"

type unavailableDriver struct{ driverAPI }

func (unavailableDriver) init() error {
	return errors.New("CUDA backend requires Linux amd64 with cgo")
}
func platformDriver() driverAPI { return unavailableDriver{} }
