package cuda

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"testing"

	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
)

func TestVectorModuleReuse(t *testing.T) {
	f := &fakeDriver{major: 6, minor: 1}
	_, exec, _ := setupFakeCUDA(t, f)
	exerciseVectorOperations(t, exec, vector.Float32())
	exerciseVectorOperations(t, exec, vector.Float64())
	if f.modules != 1 {
		t.Fatalf("module cached: got %d", f.modules)
	}
}

func TestVectorCancellationAndLaunchFailure(t *testing.T) {
	f := &fakeDriver{major: 6, minor: 1}
	_, exec, _ := setupFakeCUDA(t, f)
	b, v := allocVector[float64](t, exec, 2)
	defer b.Close()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := vector.Scale64(ctx, exec, v, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if f.modules != 0 || f.launches != 0 {
		t.Fatal("native invocation after cancellation")
	}
	f.launchErr = errors.New("fake launch failure")
	before := f.launches
	if err := vector.Scale64(context.Background(), exec, v, 2); !errors.Is(err, f.launchErr) {
		t.Fatal(err)
	}
	if f.launches != before+1 {
		t.Fatal("retry after launch failure")
	}
}

func TestVectorArchitectureCompatibility(t *testing.T) {
	for _, cc := range []struct {
		major, minor int
		supported    bool
	}{
		{3, 5, false}, {5, 0, true}, {5, 2, true}, {6, 0, true},
		{6, 1, true}, {7, 5, true}, {8, 6, true}, {9, 0, true},
		{12, 0, true}, {13, 0, true},
	} {
		t.Run(fmt.Sprintf("CC%d.%d", cc.major, cc.minor), func(t *testing.T) {
			ctx := context.Background()
			f := &fakeDriver{major: cc.major, minor: cc.minor}
			_, exec, info := setupFakeCUDA(t, f)
			if !info.HasFeature(device.Feature(fmt.Sprintf("cuda.cc%d.%d", cc.major, cc.minor))) ||
				info.HasFeature(vectorPTX) != cc.supported {
				t.Fatalf("unexpected capabilities: %v", info.Features)
			}
			if !cc.supported {
				b, v := allocVector[float64](t, exec, 2)
				defer b.Close()
				if err := vector.Scale64(ctx, exec, v, 2); !errors.Is(err, dispatch.ErrUnsupportedKernel) {
					t.Fatalf("unsupported architecture: %v", err)
				}
				if _, err := vector.Float64().Norm2(ctx, exec, v); !errors.Is(err, dispatch.ErrUnsupportedKernel) {
					t.Fatalf("unsupported reduction architecture: %v", err)
				}
				if f.modules != 0 || f.launches != 0 || f.reductionLaunches != 0 {
					t.Fatal("native invocation on ineligible architecture")
				}
				return
			}
			exerciseVectorOperations(t, exec, vector.Float32())
			exerciseVectorOperations(t, exec, vector.Float64())
			if f.modules != 1 || f.launches == 0 {
				t.Fatalf("expected one JIT module and launches: %d, %d", f.modules, f.launches)
			}
		})
	}
}

func TestPTXModuleLoadFailure(t *testing.T) {
	ctx := context.Background()
	jitErr := &DriverError{Operation: "cuModuleLoadData", Code: 221, Name: "CUDA_ERROR_JIT_COMPILER_NOT_FOUND"}
	f := &fakeDriver{major: 8, minor: 6, moduleErr: jitErr}
	_, exec, _ := setupFakeCUDA(t, f)
	b, v := allocVector[float64](t, exec, 2)
	defer b.Close()
	check(t, transfer.Upload(ctx, v, []float64{1, 2}))
	if err := vector.Scale64(ctx, exec, v, 2); !errors.Is(err, jitErr) {
		t.Fatalf("JIT error not preserved: %v", err)
	}
	if f.modules != 1 || f.launches != 0 {
		t.Fatal("kernel launched after unsuccessful JIT")
	}
	got := make([]float64, 2)
	check(t, transfer.Download(ctx, got, v))
	if !reflect.DeepEqual(got, []float64{1, 2}) {
		t.Fatalf("input modified by failed JIT: %v", got)
	}
	f.moduleErr = nil
	check(t, vector.Scale64(ctx, exec, v, 2))
	check(t, vector.Scale64(ctx, exec, v, 2))
	if f.modules != 2 || f.launches != 2 {
		t.Fatal("successful module was not reused")
	}
}
