package cuda

import (
	"bytes"
	"context"
	"errors"
	"math"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/device"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// TestCUDAHardware exercises the installed NVIDIA Driver API, not fakeDriver.
// Only the CUDA provider and kernels are registered: a successful operation
// cannot silently fall back to the CPU backend.
func TestCUDAHardware(t *testing.T) {
	rt, exec, info := setupNativeCUDA(t)
	if info.ID.Kind != device.KindCUDA || info.ID.Driver != driverName ||
		info.Vendor != "NVIDIA" || info.Name == "" || info.CapacityBytes == 0 {
		t.Fatalf("invalid NVIDIA device: %+v", info)
	}
	t.Logf("NVIDIA device: %s (%s), %d MiB, features=%v",
		info.Name, info.ID, info.CapacityBytes>>20, info.Features)

	t.Run("DeviceMemory", func(t *testing.T) {
		ctx := context.Background()
		initial := bytes.Repeat([]byte{0xa5}, 4099)
		b, err := exec.Allocate(ctx, len(initial))
		check(t, err)
		t.Cleanup(func() { check(t, b.Close()) })
		if b.Device() != exec.Device() || b.Size() != len(initial) {
			t.Fatal("buffer does not belong to the opened CUDA device")
		}

		check(t, b.Write(ctx, 0, initial))
		patch := []byte{0x01, 0x02, 0x03, 0x04, 0x05}
		const offset = 257
		check(t, b.Write(ctx, offset, patch))
		gotPatch := make([]byte, len(patch))
		check(t, b.Read(ctx, offset, gotPatch))
		if !bytes.Equal(gotPatch, patch) {
			t.Fatalf("offset read: got %x, want %x", gotPatch, patch)
		}
		copy(initial[offset:], patch)
		got := make([]byte, len(initial))
		check(t, b.Read(ctx, 0, got))
		if !bytes.Equal(got, initial) {
			t.Fatal("device memory round trip or neighboring bytes corrupted")
		}
		check(t, b.Close())
		if err := b.Read(ctx, 0, got); !errors.Is(err, memory.ErrClosed) {
			t.Fatalf("read after free: %v", err)
		}
	})

	if !info.HasFeature(vectorPTX) {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" {
			t.Fatalf("CUDA kernel execution required, but %s does not support the portable vector PTX (SM 5.0+)", info.Name)
		}
		t.Skipf("device memory passed; %s does not support the portable vector PTX (SM 5.0+)", info.Name)
	}

	t.Run("Float32", func(t *testing.T) {
		exerciseVectorOperations(t, exec, vector.Float32())
		exerciseMultiBlock(t, exec, vector.Float32())
	})
	t.Run("Float64", func(t *testing.T) {
		exerciseVectorOperations(t, exec, vector.Float64())
		exerciseMultiBlock(t, exec, vector.Float64())
	})
	t.Run("ReductionsFP32", func(t *testing.T) {
		exerciseReductions(t, exec, vector.Float32())
		exerciseReductionExtremes(t, exec, vector.Float32(), math.MaxFloat32, float64(math.SmallestNonzeroFloat32))
	})
	t.Run("ReductionsFP64", func(t *testing.T) {
		exerciseReductions(t, exec, vector.Float64())
		exerciseReductionExtremes(t, exec, vector.Float64(), math.MaxFloat64/2, math.SmallestNonzeroFloat64)
		exerciseStridedReduction(t, exec)
	})
	t.Run("IndependentContexts", func(t *testing.T) {
		ctx := context.Background()
		other, err := rt.Open(ctx, info.ID)
		check(t, err)
		otherExec, err := rt.Execution(other)
		check(t, err)
		b1, v1 := allocVector[float64](t, exec, 3)
		t.Cleanup(func() { check(t, b1.Close()) })
		b2, v2 := allocVector[float64](t, otherExec, 3)
		t.Cleanup(func() { check(t, b2.Close()) })
		check(t, transfer.Upload(ctx, v1, []float64{1, 2, 3}))
		check(t, transfer.Upload(ctx, v2, []float64{10, 20, 30}))

		// Interleave work across two native CUDA contexts on the same GPU.
		check(t, vector.Scale64(ctx, exec, v1, 2))
		check(t, vector.Scale64(ctx, otherExec, v2, 3))
		check(t, vector.Scale64(ctx, exec, v1, -1))
		got := make([]float64, 3)
		check(t, transfer.Download(ctx, got, v1))
		assertHardwareVector(t, got, []float64{-2, -4, -6}, "first context")
		check(t, transfer.Download(ctx, got, v2))
		assertHardwareVector(t, got, []float64{30, 60, 90}, "second context")
		n1, err := vector.Float64().Norm1(ctx, exec, v1)
		check(t, err)
		assertReductionNear(t, n1, 12)
		n2, err := vector.Float64().Norm1(ctx, otherExec, v2)
		check(t, err)
		assertReductionNear(t, n2, 180)
		if err := vector.Scale64(ctx, otherExec, v1, 2); !errors.Is(err, view.ErrDeviceMismatch) {
			t.Fatalf("cross-context operation: %v", err)
		}
	})
}

// exerciseMultiBlock covers multiple CUDA thread blocks and a partial final
// block (the native launch uses 256 threads per block). All values use exactly
// representable binary fractions so FP32 and FP64 can be compared exactly.
func exerciseMultiBlock[T realNumber](t *testing.T, exec *compute.Execution, ops vector.Operations[T]) {
	t.Helper()
	ctx := context.Background()
	const n = 4099
	xb, x := allocVector[T](t, exec, n)
	t.Cleanup(func() { check(t, xb.Close()) })
	yb, y := allocVector[T](t, exec, n)
	t.Cleanup(func() { check(t, yb.Close()) })

	src, dst, got, want := make([]T, n), make([]T, n), make([]T, n), make([]T, n)
	for i := range src {
		src[i] = T(i%127-63) / 4
		dst[i] = T(i%67-33) / 8
		want[i] = dst[i] + T(2.5)*src[i]
	}
	check(t, transfer.Upload(ctx, x, src))
	check(t, transfer.Upload(ctx, y, dst))
	check(t, ops.AXPY(ctx, exec, y, x, T(2.5)))
	check(t, transfer.Download(ctx, got, y))
	assertHardwareVector(t, got, want, "multi-block AXPY")

	check(t, ops.Scale(ctx, exec, y, T(-0.5)))
	for i := range want {
		want[i] *= T(-0.5)
	}
	check(t, transfer.Download(ctx, got, y))
	assertHardwareVector(t, got, want, "multi-block Scale")

	reverse, err := x.Reverse()
	check(t, err)
	check(t, ops.Copy(ctx, exec, y, reverse))
	for i := range want {
		want[i] = src[n-1-i]
	}
	check(t, transfer.Download(ctx, got, y))
	assertHardwareVector(t, got, want, "multi-block reverse Copy")
	check(t, transfer.Download(ctx, got, x))
	assertHardwareVector(t, got, src, "unchanged source")
	t.Logf("validated AXPY, Scale, and reverse Copy across %d elements", n)
}

func assertHardwareVector[T realNumber](t *testing.T, got, want []T, operation string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got length %d, want %d", operation, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s: element %d: got %v, want %v", operation, i, got[i], want[i])
		}
	}
}
