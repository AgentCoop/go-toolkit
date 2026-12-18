package cuda

import (
	"context"
	"errors"
	"os"
	"reflect"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
)

// Inspect the actual selected module, not just the discovery eligibility flag.
func selectedReductionModule(t testing.TB, exec *compute.Execution) string {
	t.Helper()
	var id string
	err := exec.Run(context.Background(), func(_ context.Context, k compute.KernelContext) error {
		d, ok := k.Device().(*Device)
		if !ok {
			return errors.New("expected CUDA device")
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		id = d.reductionModule.id
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func TestReductionModuleSelection(t *testing.T) {
	rejectedVersion := &DriverError{Operation: "cuModuleLoadData", Code: 222, Name: "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"}
	rejectedArch := &DriverError{Operation: "cuModuleLoadData", Code: 209, Name: "CUDA_ERROR_NO_BINARY_FOR_GPU"}
	invalidPTX := &DriverError{Operation: "cuModuleLoadData", Code: 218, Name: "CUDA_ERROR_INVALID_PTX"}
	oom := &DriverError{Operation: "cuModuleLoadData", Code: 2, Name: "CUDA_ERROR_OUT_OF_MEMORY"}
	for _, tc := range []struct {
		name              string
		major, minor, api int
		portable          bool
		warpErr           error
		wantID            string
		attempts          []string
		wantErr           error
	}{
		{"old GPU", 5, 0, 13000, false, nil, portableReduction.id, []string{"portable"}, nil},
		{"old driver", 8, 6, 10020, false, nil, portableReduction.id, []string{"portable"}, nil},
		{"PTX7 boundary", 6, 0, 11000, false, nil, warpReduction.id, []string{"warp"}, nil},
		{"Pascal modern driver", 6, 1, 13000, false, nil, warpReduction.id, []string{"warp"}, nil},
		{"future GPU", 12, 0, 13000, false, nil, warpReduction.id, []string{"warp"}, nil},
		{"force portable", 8, 6, 13000, true, nil, portableReduction.id, []string{"portable"}, nil},
		{"unsupported PTX", 8, 6, 13000, false, rejectedVersion, portableReduction.id, []string{"warp", "portable"}, nil},
		{"no binary", 8, 6, 13000, false, rejectedArch, portableReduction.id, []string{"warp", "portable"}, nil},
		{"invalid PTX", 8, 6, 13000, false, invalidPTX, "", []string{"warp"}, invalidPTX},
		{"out of memory", 8, 6, 13000, false, oom, "", []string{"warp"}, oom},
		{"below minimum CUDA", 6, 1, 8000, false, nil, "", nil, dispatch.ErrUnsupportedKernel},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			f := &fakeDriver{major: tc.major, minor: tc.minor, driverAPIVersion: tc.api, warpModuleErr: tc.warpErr}
			_, exec, info := setupCUDA(t, &Provider{api: f, portableOnly: tc.portable}, true)
			if info.HasFeature(warpReductionPTX) != (tc.major >= 6 && tc.api >= 11000) {
				t.Fatalf("wrong feature eligibility: %v", info.Features)
			}
			b, v := allocVector[float64](t, exec, 257)
			defer b.Close()
			data := make([]float64, 257)
			data[0] = 3
			data[256] = 4
			check(t, transfer.Upload(ctx, v, data))
			got, err := vector.Float64().Norm2(ctx, exec, v)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) || f.reductionLaunches != 0 {
					t.Fatalf("got %v, %d launches; want %v", err, f.reductionLaunches, tc.wantErr)
				}
			} else {
				check(t, err)
				if got != 5 {
					t.Fatal(got)
				}
				got, err = vector.Float64().Norm2(ctx, exec, v)
				check(t, err)
				if got != 5 {
					t.Fatal(got)
				}
			}
			if id := selectedReductionModule(t, exec); id != tc.wantID {
				t.Fatalf("selected %q, want %q", id, tc.wantID)
			}
			if !reflect.DeepEqual(f.moduleVariants, tc.attempts) {
				t.Fatalf("module attempts %v, want %v", f.moduleVariants, tc.attempts)
			}
		})
	}
}

func TestOptimizedLaunchFailureDoesNotFallback(t *testing.T) {
	ctx := context.Background()
	f := &fakeDriver{major: 6, minor: 1, driverAPIVersion: 13000, reductionErr: &DriverError{Operation: "cuLaunchKernel", Code: 209, Name: "CUDA_ERROR_NO_BINARY_FOR_GPU"}}
	_, exec, _ := setupFakeCUDA(t, f)
	b, v := allocVector[float32](t, exec, 257)
	defer b.Close()
	_, err := vector.Float32().Norm1(ctx, exec, v)
	if !errors.Is(err, f.reductionErr) {
		t.Fatal(err)
	}
	if f.reductionLaunches != 1 || !reflect.DeepEqual(f.moduleVariants, []string{"warp"}) {
		t.Fatal("retried a failed kernel launch")
	}
	if id := selectedReductionModule(t, exec); id != warpReduction.id {
		t.Fatal(id)
	}
}

// Exercise the entire numerical contract on both module versions using the
// native driver. Strict mode is useful on a known capable GPU/driver.
func TestCUDAHardwarePTXVariants(t *testing.T) {
	required := os.Getenv("CUDA_REQUIRE_GPU") == "1"
	warpRequired := os.Getenv("CUDA_REQUIRE_WARP_PTX") == "1"
	for _, mode := range []struct {
		name     string
		provider *Provider
	}{
		{"Portable", NewPortable()},
		{"Auto", New()},
	} {
		t.Run(mode.name, func(t *testing.T) {
			_, exec, info := setupCUDA(t, mode.provider, required || warpRequired)
			if !info.HasFeature(vectorPTX) {
				if required || warpRequired {
					t.Fatal("portable PTX not supported")
				}
				t.Skip("portable PTX not supported")
			}
			exerciseReductions(t, exec, vector.Float32())
			exerciseReductions(t, exec, vector.Float64())
			exerciseReductionExtremes(t, exec, vector.Float32(), 1e30, 1e-40)
			exerciseReductionExtremes(t, exec, vector.Float64(), 1e300, 1e-300)
			exerciseStridedReduction(t, exec)
			selected := selectedReductionModule(t, exec)
			t.Logf("%s selected %s, features=%v", mode.name, selected, info.Features)
			if mode.name == "Portable" && selected != portableReduction.id {
				t.Fatal("portable mode selected optimized PTX")
			}
			if mode.name == "Auto" && warpRequired && selected != warpReduction.id {
				t.Fatal("optimized PTX required but not selected")
			}
		})
	}
}
