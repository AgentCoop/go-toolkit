package dispatch_test

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/device"
	"go-toolkit/compute/dispatch"
)

type kernel func() string

func req(t testing.TB) (dispatch.Key, dispatch.Request) {
	t.Helper()
	d, err := descriptor.NewContiguous(descriptor.Float64, descriptor.Shape{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	q := dispatch.Request{Device: device.Info{ID: device.ID{Kind: device.KindCPU, Driver: "go"}}, Operands: []descriptor.Descriptor{d}}
	key, err := q.Key()
	if err != nil {
		t.Fatal(err)
	}
	return key, q
}

func cand(id string, priority int) dispatch.Candidate[kernel] {
	return dispatch.Candidate[kernel]{ID: id, Priority: priority, Kernel: func() string { return id }}
}
func register(t testing.TB, r *dispatch.Registry, op dispatch.Operation[kernel], key dispatch.Key, c dispatch.Candidate[kernel]) {
	t.Helper()
	if err := dispatch.Register(r, op, key, c); err != nil {
		t.Fatal(err)
	}
}
func freeze(t testing.TB, r *dispatch.Registry) {
	t.Helper()
	if err := r.Freeze(); err != nil {
		t.Fatal(err)
	}
}
func selected(t *testing.T, r *dispatch.Registry, op dispatch.Operation[kernel], key dispatch.Key, q dispatch.Request, want string) {
	t.Helper()
	fn, err := dispatch.Resolve(r, op, key, q)
	if err != nil {
		t.Fatal(err)
	}
	if got := fn(); got != want {
		t.Fatalf("selected %q, want %q", got, want)
	}
}
func check(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("error = %v, want %v", err, want)
	}
}

func TestSelection(t *testing.T) {
	key, q := req(t)
	r := dispatch.New()
	op := dispatch.Define[kernel]("test.select")
	portable := cand("go", 0)
	portable.Deterministic = true
	avx := cand("avx2", 50)
	avx.Requires = []device.Feature{"cpu.avx2"}
	avx.Driver = "go"
	native := cand("native", 100)
	native.Driver = "native"
	special := cand("shape", 75)
	special.Requires = []device.Feature{"cpu.avx2"}
	special.Supports = func(q dispatch.Request) bool {
		return len(q.Operands) == 2 && q.Operands[1].DType == descriptor.Float32
	}
	for _, c := range []dispatch.Candidate[kernel]{avx, portable, native, special} {
		register(t, r, op, key, c)
	}
	avx.Requires[0] = "changed" // registered copy is independent of the caller
	freeze(t, r)
	selected(t, r, op, key, q, "go")
	q.Device.Features = []device.Feature{"cpu.avx2"}
	selected(t, r, op, key, q, "avx2")
	extra, err := descriptor.NewContiguous(descriptor.Float32, descriptor.Shape{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	q.Operands = append(q.Operands, extra)
	selected(t, r, op, key, q, "shape")
	q.Deterministic = true
	selected(t, r, op, key, q, "go")
	q.Deterministic = false
	q.Device.ID.Driver = "native"
	selected(t, r, op, key, q, "native")
}

func TestStablePriority(t *testing.T) {
	key, q := req(t)
	r := dispatch.New()
	op := dispatch.Define[kernel]("test.tie")
	maxInt := int(^uint(0) >> 1)
	for _, c := range []dispatch.Candidate[kernel]{cand("z", maxInt), cand("lowest", -maxInt-1), cand("a", maxInt)} {
		register(t, r, op, key, c)
	}
	freeze(t, r)
	selected(t, r, op, key, q, "a")
	freeze(t, r)
	check(t, dispatch.Register(r, op, key, cand("new", 0)), dispatch.ErrFrozen)
}

func TestRegistrationValidation(t *testing.T) {
	key, q := req(t)
	var r dispatch.Registry
	var zero dispatch.Operation[kernel]
	op := dispatch.Define[kernel]("test.registration")
	check(t, dispatch.Register(&r, zero, key, cand("valid", 0)), dispatch.ErrInvalidOperation)
	_, err := dispatch.Resolve(&r, op, key, q)
	check(t, err, dispatch.ErrNotFrozen)
	check(t, dispatch.Register(&r, op, dispatch.Key{}, cand("valid", 0)), dispatch.ErrInvalidKey)
	check(t, dispatch.Register(&r, op, key, cand("", 0)), dispatch.ErrInvalidCandidate)
	invalid := cand("nil", 0)
	invalid.Kernel = nil
	check(t, dispatch.Register(&r, op, key, invalid), dispatch.ErrInvalidCandidate)
	invalid = cand("driver", 0)
	invalid.Driver = "BAD"
	check(t, dispatch.Register(&r, op, key, invalid), dispatch.ErrInvalidCandidate)
	invalid = cand("feature", 0)
	invalid.Requires = []device.Feature{""}
	check(t, dispatch.Register(&r, op, key, invalid), dispatch.ErrInvalidCandidate)
	register(t, &r, op, key, cand("go", 0))
	check(t, dispatch.Register(&r, op, key, cand("go", 1)), dispatch.ErrDuplicateCandidate)
	other := dispatch.Define[kernel]("test.registration")
	check(t, dispatch.Register(&r, other, key, cand("second", 0)), dispatch.ErrOperationConflict)
	otherSig := dispatch.Define[func() int]("test.registration")
	check(t, dispatch.Register(&r, otherSig, key, dispatch.Candidate[func() int]{ID: "different", Kernel: func() int { return 1 }}), dispatch.ErrOperationConflict)
	otherKey := key
	otherKey.DType = descriptor.Float32
	register(t, &r, op, otherKey, cand("go", 0)) // candidate IDs are scoped to a bucket
	freeze(t, &r)
	_, err = dispatch.Resolve(&r, other, key, q)
	check(t, err, dispatch.ErrOperationConflict)
	_, err = dispatch.Resolve(&r, zero, key, q)
	check(t, err, dispatch.ErrInvalidOperation)
	selected(t, &r, op, key, q, "go")
	check(t, dispatch.Register[kernel](nil, op, key, cand("go", 0)), dispatch.ErrInvalidRegistry)
	_, err = dispatch.Resolve[kernel](nil, op, key, q)
	check(t, err, dispatch.ErrInvalidRegistry)
	var nilRegistry *dispatch.Registry
	check(t, nilRegistry.Freeze(), dispatch.ErrInvalidRegistry)
}

func TestInvalidDefinition(t *testing.T) {
	for _, fn := range []func(){
		func() { dispatch.Define[int]("test.notfunc") },
		func() { dispatch.Define[kernel]("") },
		func() { dispatch.Define[kernel]("Bad Name") },
	} {
		func() {
			defer func() {
				got := recover()
				err, ok := got.(error)
				if !ok || !errors.Is(err, dispatch.ErrInvalidOperation) {
					t.Errorf("panic = %v", got)
				}
			}()
			fn()
		}()
	}
}

func TestRequestValidationAndNoDeviceFallback(t *testing.T) {
	key, q := req(t)
	r := dispatch.New()
	op := dispatch.Define[kernel]("test.device")
	register(t, r, op, key, cand("cpu", 0))
	freeze(t, r)
	bad := q
	bad.Primary = 1
	_, err := dispatch.Resolve(r, op, key, bad)
	check(t, err, dispatch.ErrInvalidRequest)
	bad = q
	bad.Device.ID.Driver = ""
	_, err = dispatch.Resolve(r, op, key, bad)
	check(t, err, dispatch.ErrInvalidRequest)
	bad = q
	bad.Operands = append([]descriptor.Descriptor{}, q.Operands...)
	bad.Operands = append(bad.Operands, descriptor.Descriptor{})
	_, err = dispatch.Resolve(r, op, key, bad)
	check(t, err, dispatch.ErrInvalidRequest)
	gpu := q
	gpu.Device.ID.Kind = device.KindCUDA
	gpu.Device.ID.Driver = "nvidia"
	_, err = dispatch.Resolve(r, op, key, gpu)
	check(t, err, dispatch.ErrInvalidRequest)
	gpuKey, err := gpu.Key()
	if err != nil {
		t.Fatal(err)
	}
	_, err = dispatch.Resolve(r, op, gpuKey, gpu)
	check(t, err, dispatch.ErrUnsupportedKernel)
	missing := dispatch.Define[kernel]("test.missing")
	_, err = dispatch.Resolve(r, missing, key, q)
	check(t, err, dispatch.ErrUnsupportedKernel)
	q.Deterministic = true
	_, err = dispatch.Resolve(r, op, key, q)
	check(t, err, dispatch.ErrUnsupportedKernel)
}

func TestConcurrentRegistrationAndResolution(t *testing.T) {
	key, q := req(t)
	r := dispatch.New()
	op := dispatch.Define[kernel]("test.concurrent")
	const n = 32
	var wg sync.WaitGroup
	var duplicateWins atomic.Int32
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func(i int) {
			defer wg.Done()
			id := fmt.Sprintf("kernel.%02d", i)
			if err := dispatch.Register(r, op, key, cand(id, i)); err != nil {
				t.Error(err)
			}
			err := dispatch.Register(r, op, key, cand("duplicate", -1))
			if err == nil {
				duplicateWins.Add(1)
			} else if !errors.Is(err, dispatch.ErrDuplicateCandidate) {
				t.Error(err)
			}
		}(i)
	}
	wg.Wait()
	if duplicateWins.Load() != 1 {
		t.Fatalf("duplicate registration wins: %d", duplicateWins.Load())
	}
	// Publication may race with registration, but they must have a well-defined
	// order; one candidate either registers before freeze or receives ErrFrozen.
	wg.Add(2)
	go func() {
		defer wg.Done()
		if err := r.Freeze(); err != nil {
			t.Error(err)
		}
	}()
	go func() {
		defer wg.Done()
		if err := dispatch.Register(r, op, key, cand("late", -10)); err != nil && !errors.Is(err, dispatch.ErrFrozen) {
			t.Error(err)
		}
	}()
	wg.Wait()
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				f, err := dispatch.Resolve(r, op, key, q)
				if err != nil || f() != "kernel.31" {
					t.Errorf("unexpected resolution: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func BenchmarkResolve(b *testing.B) {
	key, q := req(b)
	r := dispatch.New()
	op := dispatch.Define[kernel]("bench.resolve")
	register(b, r, op, key, cand("go", 0))
	freeze(b, r)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := dispatch.Resolve(r, op, key, q); err != nil {
			b.Fatal(err)
		}
	}
}
