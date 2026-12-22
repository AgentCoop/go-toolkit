//go:build !linux || !cuda || !vulkan || !cgo

package vulkancuda

func RoundTrip(int) (RoundTripResult, error) { return RoundTripResult{}, ErrUnavailable }
