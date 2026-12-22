package vulkancuda

// RoundTripResult describes a hardware validation on an adapter selected by
// matching Vulkan device UUID to a CUDA device, not by device-list index.
type RoundTripResult struct {
	Adapter                    string
	Bytes                      uint64
	VulkanPattern, CUDAPattern uint32
}
