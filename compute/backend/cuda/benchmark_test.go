package cuda

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/ops/transfer"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// BenchmarkVectorBackends runs the same public vector operations on the
// portable Go CPU kernels and real CUDA driver. Device allocation, initialization,
// warmup, and correctness checks are untimed. Transfer includes the input
// uploads and result download on every iteration; Resident excludes them.
// MB/s counts logical kernel bytes, not measured PCIe or DRAM traffic.
func BenchmarkVectorBackends(b *testing.B) {
	portable, _ := benchmarkExecution(b, cpu.New(), cpu.PortableKernelsWithWorkers(1), false)
	serial, _ := benchmarkExecution(b, cpu.New(), cpu.KernelsWithWorkers(1), false)
	parallel, _ := benchmarkExecution(b, cpu.New(), cpu.Kernels(), false)
	gpu, reason := benchmarkExecution(b, New(), Kernels(), true)
	if gpu == nil && os.Getenv("CUDA_REQUIRE_GPU") == "1" {
		b.Fatalf("CUDA required: %s", reason)
	}
	benchmarkPrecision(b, "FP32", vector.Float32(), portable, serial, parallel, gpu, reason)
	benchmarkPrecision(b, "FP64", vector.Float64(), portable, serial, parallel, gpu, reason)
}

func benchmarkExecution(b *testing.B, p backend.Provider, k backend.KernelProvider, cuda bool) (*compute.Execution, string) {
	b.Helper()
	ctx := context.Background()
	rt, err := compute.New(ctx, compute.Options{}.WithBackend(p), compute.Options{}.WithKernels(k))
	benchmarkCheck(b, err)
	b.Cleanup(func() { benchmarkCheck(b, rt.Close()) })
	infos, err := rt.Devices(ctx)
	if cuda && errors.Is(err, backend.ErrUnavailable) {
		return nil, err.Error()
	}
	benchmarkCheck(b, err)
	for _, info := range infos {
		if cuda && !info.HasFeature(vectorPTX) {
			continue
		}
		dev, err := rt.Open(ctx, info.ID)
		benchmarkCheck(b, err)
		exec, err := rt.Execution(dev)
		benchmarkCheck(b, err)
		return exec, ""
	}
	if cuda {
		return nil, "no GPU supporting the portable vector PTX (SM 5.0+)"
	}
	b.Fatal("CPU device not found")
	return nil, ""
}

func benchmarkPrecision[T realNumber](b *testing.B, precision string, ops vector.Operations[T], portable, serial, parallel, gpu *compute.Execution, reason string) {
	for _, op := range []string{"AXPY", "Scale", "Copy"} {
		for _, n := range []int{16, 1024, 65536, 1 << 20, 1 << 23} {
			for _, mode := range []struct {
				name              string
				exec              *compute.Execution
				device, transfers bool
			}{
				{"CPUPortable1", portable, false, false},
				{"CPU1", serial, false, false},
				{"CPUAuto", parallel, false, false},
				{"CUDAResident", gpu, true, false},
				{"CUDATransfer", gpu, true, true},
			} {
				b.Run(fmt.Sprintf("%s/%s/n=%d/%s", precision, op, n, mode.name), func(b *testing.B) {
					if mode.exec == nil {
						b.Skip(reason)
					}
					benchmarkVector(b, mode.exec, ops, op, n, mode.device, mode.transfers)
				})
			}
		}
	}
}

func benchmarkVector[T realNumber](b *testing.B, exec *compute.Execution, ops vector.Operations[T], op string, n int, onGPU, transfers bool) {
	ctx := context.Background()
	src, initial, result := make([]T, n), make([]T, n), make([]T, n)
	for i := range src {
		src[i] = T(i%127-63) / 4
		initial[i] = T(i%67-33) / 8
	}
	var x, y view.Vector[T]
	var err error
	if onGPU {
		allocate := func() view.Vector[T] {
			buf, err := exec.Allocate(ctx, n*view.DTypeOf[T]().Size())
			benchmarkCheck(b, err)
			b.Cleanup(func() { benchmarkCheck(b, buf.Close()) })
			v, err := view.NewBufferVector[T](buf, n)
			benchmarkCheck(b, err)
			return v
		}
		x, y = allocate(), allocate()
	} else {
		x, err = view.NewVector(exec.Device(), src)
		benchmarkCheck(b, err)
		y, err = view.NewVector(exec.Device(), result)
		benchmarkCheck(b, err)
	}
	reset := func() {
		if onGPU {
			if op != "Scale" {
				benchmarkCheck(b, transfer.Upload(ctx, x, src))
			}
			if op != "Copy" {
				benchmarkCheck(b, transfer.Upload(ctx, y, initial))
			}
		} else {
			copy(result, initial)
		}
	}
	run := func(i int) {
		if transfers {
			reset()
		}
		// Alternate the AXPY update so repeated iterations cannot drift or
		// overflow. The binary-fraction inputs give exact CPU/GPU references.
		switch op {
		case "AXPY":
			alpha := T(1)
			if i%2 != 0 {
				alpha = -1
			}
			benchmarkCheck(b, ops.AXPY(ctx, exec, y, x, alpha))
		case "Scale":
			benchmarkCheck(b, ops.Scale(ctx, exec, y, T(-1)))
		case "Copy":
			benchmarkCheck(b, ops.Copy(ctx, exec, y, x))
		}
		if transfers {
			benchmarkCheck(b, transfer.Download(ctx, result, y))
		}
	}

	reset()
	run(0)
	reset()
	bytesPerElement := 2
	if op == "AXPY" {
		bytesPerElement = 3
	}
	b.SetBytes(int64(n) * int64(view.DTypeOf[T]().Size()) * int64(bytesPerElement))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run(i)
	}
	b.StopTimer()

	if onGPU && !transfers {
		benchmarkCheck(b, transfer.Download(ctx, result, y))
	}
	for i, got := range result {
		want := initial[i]
		switch op {
		case "AXPY":
			if b.N%2 == 1 {
				want += src[i]
			} else if transfers {
				want -= src[i]
			}
		case "Scale":
			if transfers || b.N%2 == 1 {
				want = -want
			}
		case "Copy":
			want = src[i]
		}
		if got != want {
			b.Fatalf("%s result[%d] = %v, want %v", op, i, got, want)
		}
	}
}

func benchmarkCheck(b *testing.B, err error) {
	if err != nil {
		b.Helper()
		b.Fatal(err)
	}
}
