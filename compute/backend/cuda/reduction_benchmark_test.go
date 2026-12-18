package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// BenchmarkReductionBackends measures the current portable CPU reductions
// (serial and automatic workers) and synchronous CUDA reductions.
// CUDAResident times the scalar return to host but not vector uploads.
// CUDATransfer also includes all input uploads. Allocation and module warmup
// are outside the timed interval. MB/s counts logical input data only.
func BenchmarkReductionBackends(b *testing.B) {
	serial, _ := benchmarkExecution(b, cpu.New(), cpu.KernelsWithWorkers(1), false)
	host, _ := benchmarkExecution(b, cpu.New(), cpu.Kernels(), false)
	gpu, reason := benchmarkExecution(b, New(), Kernels(), true)
	if gpu == nil && os.Getenv("CUDA_REQUIRE_GPU") == "1" {
		b.Fatalf("CUDA required: %s", reason)
	}
	benchmarkReductionPrecision(b, "FP32", vector.Float32(), serial, host, gpu, reason)
	benchmarkReductionPrecision(b, "FP64", vector.Float64(), serial, host, gpu, reason)
}

func benchmarkReductionPrecision[T realNumber](b *testing.B, precision string, ops vector.Operations[T], serial, host, gpu *compute.Execution, reason string) {
	for _, op := range []string{"Dot", "DotConj", "Norm1", "Norm2", "NormInf"} {
		for _, n := range []int{16, 65536, 1 << 20, 1 << 23} {
			for _, mode := range []struct {
				name             string
				exec             *compute.Execution
				device, transfer bool
			}{
				{"CPU1", serial, false, false},
				{"CPUAuto", host, false, false},
				{"CUDAResident", gpu, true, false},
				{"CUDATransfer", gpu, true, true},
			} {
				b.Run(fmt.Sprintf("%s/%s/n=%d/%s", precision, op, n, mode.name), func(b *testing.B) {
					if mode.exec == nil {
						b.Skip(reason)
					}
					benchmarkReduction(b, mode.exec, ops, op, n, mode.device, mode.transfer)
				})
			}
		}
	}
}

func benchmarkReduction[T realNumber](b *testing.B, exec *compute.Execution, ops vector.Operations[T], op string, n int, onGPU, transfers bool) {
	ctx := context.Background()
	src := make([]T, n)
	binary := op == "Dot" || op == "DotConj"
	var other []T
	if binary {
		other = make([]T, n)
	}
	var reference float64
	for i := range src {
		src[i] = T(i%7 - 3)
		v := float64(src[i])
		if binary {
			other[i] = T(i%5 - 2)
			reference += v * float64(other[i])
			continue
		}
		switch op {
		case "Norm1":
			reference += math.Abs(v)
		case "Norm2":
			reference += v * v
		case "NormInf":
			reference = max(reference, math.Abs(v))
		}
	}
	if op == "Norm2" {
		reference = math.Sqrt(reference)
	}
	makeView := func(data []T) view.Vector[T] {
		if !onGPU {
			v, err := view.NewVector(exec.Device(), data)
			benchmarkCheck(b, err)
			return v
		}
		buffer, err := exec.Allocate(ctx, len(data)*view.DTypeOf[T]().Size())
		benchmarkCheck(b, err)
		b.Cleanup(func() { benchmarkCheck(b, buffer.Close()) })
		v, err := view.NewBufferVector[T](buffer, len(data))
		benchmarkCheck(b, err)
		benchmarkCheck(b, transfer.Upload(ctx, v, data))
		return v
	}
	x := makeView(src)
	var y view.Vector[T]
	if binary {
		y = makeView(other)
	}
	run := func() float64 {
		if transfers {
			benchmarkCheck(b, transfer.Upload(ctx, x, src))
			if binary {
				benchmarkCheck(b, transfer.Upload(ctx, y, other))
			}
		}
		switch op {
		case "Dot":
			v, e := ops.Dot(ctx, exec, x, y)
			benchmarkCheck(b, e)
			return float64(v)
		case "DotConj":
			v, e := ops.DotConj(ctx, exec, x, y)
			benchmarkCheck(b, e)
			return float64(v)
		case "Norm1":
			v, e := ops.Norm1(ctx, exec, x)
			benchmarkCheck(b, e)
			return v
		case "Norm2":
			v, e := ops.Norm2(ctx, exec, x)
			benchmarkCheck(b, e)
			return v
		case "NormInf":
			v, e := ops.NormInf(ctx, exec, x)
			benchmarkCheck(b, e)
			return v
		}
		b.Fatal("unknown reduction")
		return 0
	}
	// Warm up module and cached scratch before measuring.
	got := run()
	if math.IsNaN(got) || math.Abs(got-reference) > 1e-8*max(1, math.Abs(reference)) {
		b.Fatalf("%s warmup got %g want %g", op, got, reference)
	}
	numInputs := 1
	if binary {
		numInputs = 2
	}
	b.SetBytes(int64(n) * int64(view.DTypeOf[T]().Size()) * int64(numInputs))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		got = run()
	}
	b.StopTimer()
	if math.IsNaN(got) || math.Abs(got-reference) > 1e-8*max(1, math.Abs(reference)) {
		b.Fatalf("%s got %g want %g", op, got, reference)
	}
}

// BenchmarkReductionPTXVariants compares exactly the same API and data on
// one GPU using the baseline shared-memory tree and the newer warp tree.
// Both modes include the scalar readback and exclude input transfers/JIT.
func BenchmarkReductionPTXVariants(b *testing.B) {
	portable, pReason := benchmarkExecution(b, NewPortable(), Kernels(), true)
	auto, aReason := benchmarkExecution(b, New(), Kernels(), true)
	if portable == nil || auto == nil {
		if os.Getenv("CUDA_REQUIRE_GPU") == "1" || os.Getenv("CUDA_REQUIRE_WARP_PTX") == "1" {
			b.Fatalf("CUDA required: %s %s", pReason, aReason)
		}
		b.Skipf("CUDA unavailable: %s %s", pReason, aReason)
	}
	warm := func(exec *compute.Execution) string {
		ctx := context.Background()
		buffer, err := exec.Allocate(ctx, 8)
		benchmarkCheck(b, err)
		defer func() { benchmarkCheck(b, buffer.Close()) }()
		v, err := view.NewBufferVector[float64](buffer, 1)
		benchmarkCheck(b, err)
		benchmarkCheck(b, transfer.Upload(ctx, v, []float64{1}))
		_, err = vector.Float64().Norm1(ctx, exec, v)
		benchmarkCheck(b, err)
		return selectedReductionModule(b, exec)
	}
	if id := warm(portable); id != portableReduction.id {
		b.Fatalf("portable mode selected %s", id)
	}
	if id := warm(auto); id != warpReduction.id {
		if os.Getenv("CUDA_REQUIRE_WARP_PTX") == "1" {
			b.Fatalf("warp module required, selected %s", id)
		}
		b.Skipf("warp module unavailable, selected %s", id)
	}
	benchmarkPTXPrecision(b, "FP32", vector.Float32(), portable, auto)
	benchmarkPTXPrecision(b, "FP64", vector.Float64(), portable, auto)
}

func benchmarkPTXPrecision[T realNumber](b *testing.B, precision string, ops vector.Operations[T], portable, warp *compute.Execution) {
	for _, op := range []string{"Dot", "Norm1", "Norm2", "NormInf"} {
		for _, n := range []int{16, 65536, 1 << 20, 1 << 23} {
			for _, mode := range []struct {
				name string
				exec *compute.Execution
			}{
				{"PTX60", portable}, {"PTX70Warp", warp},
			} {
				b.Run(fmt.Sprintf("%s/%s/n=%d/%s", precision, op, n, mode.name), func(b *testing.B) {
					benchmarkReduction(b, mode.exec, ops, op, n, true, false)
				})
			}
		}
	}
}
