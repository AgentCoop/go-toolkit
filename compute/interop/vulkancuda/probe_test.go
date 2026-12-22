//go:build linux && cuda && vulkan && cgo

package vulkancuda

import (
	"os"
	"testing"
)

func TestVulkanCUDARoundTrip(t *testing.T) {
	if os.Getenv("TEST_VULKAN_CUDA") != "1" {
		t.Skip("set TEST_VULKAN_CUDA=1")
	}
	r, err := RoundTrip(0)
	if err != nil {
		t.Fatal(err)
	}
	if r.Bytes != 4096 || r.VulkanPattern == r.CUDAPattern || r.Adapter == "" {
		t.Fatal(r)
	}
	t.Logf("%s: shared %d bytes, Vulkan 0x%08x -> CUDA 0x%08x, both external semaphore directions verified", r.Adapter, r.Bytes, r.VulkanPattern, r.CUDAPattern)
}
