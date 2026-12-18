package device_test

import (
	"errors"
	"testing"

	"go-toolkit/compute/device"
)

func TestID(t *testing.T) {
	tests := []struct {
		name string
		id   device.ID
		ok   bool
	}{
		{"CPU", device.ID{Kind: device.KindCPU, Driver: "go", Ordinal: 0}, true},
		{"CUDA", device.ID{Kind: device.KindCUDA, Driver: "nvidia.cuda", Ordinal: 3}, true},
		{"custom", device.ID{Kind: "fpga", Driver: "vendor_x-v1", Ordinal: 1}, true},
		{"zero", device.ID{}, false},
		{"no kind", device.ID{Driver: "go"}, false},
		{"no driver", device.ID{Kind: device.KindCPU}, false},
		{"negative", device.ID{Kind: device.KindCPU, Driver: "go", Ordinal: -1}, false},
		{"whitespace", device.ID{Kind: device.KindCPU, Driver: "a b"}, false},
		{"uppercase", device.ID{Kind: "CPU", Driver: "go"}, false},
		{"separator", device.ID{Kind: device.KindCPU, Driver: "go:1"}, false},
		{"punctuation prefix", device.ID{Kind: device.KindCPU, Driver: ".go"}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.id.Validate()
			if tt.ok {
				if err != nil {
					t.Fatalf("Validate() = %v", err)
				}
			} else if !errors.Is(err, device.ErrInvalidID) {
				t.Fatalf("Validate() = %v, want ErrInvalidID", err)
			}
		})
	}
}

func TestIDString(t *testing.T) {
	id := device.ID{Kind: device.KindCUDA, Driver: "nvidia", Ordinal: 2}
	if got := id.String(); got != "cuda/nvidia:2" {
		t.Fatalf("String() = %q", got)
	}
}

func TestInfoClone(t *testing.T) {
	info := device.Info{
		ID:       device.ID{Kind: device.KindCPU, Driver: "go"},
		Features: []device.Feature{"cpu.avx2", "cpu.fma"},
	}
	clone := info.Clone()
	if !clone.HasFeature("cpu.avx2") || clone.HasFeature("cuda.tensor_core") {
		t.Fatal("unexpected feature lookup")
	}
	clone.Features[0] = "cpu.sse2"
	if !info.HasFeature("cpu.avx2") || info.HasFeature("cpu.sse2") {
		t.Fatal("Clone aliases source features")
	}
	if (device.Info{}).Clone().Features != nil {
		t.Fatal("Clone should preserve nil features")
	}
}
