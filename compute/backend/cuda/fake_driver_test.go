package cuda

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"sync"
)

// fakeDriver exercises the provider, memory, typed views, dispatch and launch
// arguments without pretending that actual CUDA execution has been tested.
type fakeDriver struct {
	mu                sync.Mutex
	next              uintptr
	ptr               uint64
	allocs            map[uintptr]map[uint64][]byte
	modules           int
	destroyed         int
	launches          int
	reductionLaunches int
	reductionArgs     []reductionArgs
	reductionErr      error
	moduleErr         error
	launchErr         error
	launchStarted     chan struct{}
	launchRelease     chan struct{}
	major, minor      int
	driverAPIVersion  int
	warpModuleErr     error
	moduleVariants    []string
}

func (f *fakeDriver) init() error         { return nil }
func (f *fakeDriver) count() (int, error) { return 1, nil }
func (f *fakeDriver) info(int) (gpuInfo, error) {
	version := f.driverAPIVersion
	if version == 0 {
		version = minPortableDriverAPI
	}
	return gpuInfo{name: "fake NVIDIA", capacity: 5 << 30, major: f.major, minor: f.minor, driverAPIVersion: version}, nil
}
func (f *fakeDriver) create(int) (uintptr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.next++
	if f.allocs == nil {
		f.allocs = make(map[uintptr]map[uint64][]byte)
	}
	f.allocs[f.next] = make(map[uint64][]byte)
	return f.next, nil
}
func (f *fakeDriver) destroy(ctx uintptr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.allocs, ctx)
	f.destroyed++
	return nil
}
func (f *fakeDriver) alloc(ctx uintptr, size int) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	// Advance by the current allocation size, so a later smaller allocation
	// cannot overlap an earlier large workspace.
	if f.ptr == 0 {
		f.ptr = 4096
	}
	ptr := f.ptr
	f.ptr += uint64(size) + 4096
	f.allocs[ctx][ptr] = make([]byte, size)
	return ptr, nil
}
func (f *fakeDriver) free(ctx uintptr, ptr uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.allocs[ctx][ptr]; !ok {
		return errors.New("invalid fake free")
	}
	delete(f.allocs[ctx], ptr)
	return nil
}
func (f *fakeDriver) lookup(ctx uintptr, ptr uint64, n int) []byte {
	for base, data := range f.allocs[ctx] {
		if ptr >= base && ptr-base <= uint64(len(data)) && uint64(n) <= uint64(len(data))-(ptr-base) {
			return data[int(ptr-base) : int(ptr-base)+n]
		}
	}
	panic("fake native pointer out of bounds")
}
func (f *fakeDriver) read(ctx uintptr, ptr uint64, dst []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(dst, f.lookup(ctx, ptr, len(dst)))
	return nil
}
func (f *fakeDriver) write(ctx uintptr, ptr uint64, src []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(f.lookup(ctx, ptr, len(src)), src)
	return nil
}
func (f *fakeDriver) module(ctx uintptr, image []byte) (uintptr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(image) == 0 || image[len(image)-1] != 0 {
		return 0, errors.New("invalid image")
	}
	variant := "portable"
	switch {
	case bytes.HasPrefix(image, []byte(".version 6.0\n.target sm_50\n")):
	case bytes.HasPrefix(image, []byte(".version 7.0\n.target sm_60\n")):
		variant = "warp"
	default:
		return 0, errors.New("invalid image")
	}
	f.modules++
	f.moduleVariants = append(f.moduleVariants, variant)
	if f.moduleErr != nil {
		return 0, f.moduleErr
	}
	if variant == "warp" && f.warpModuleErr != nil {
		return 0, f.warpModuleErr
	}
	return uintptr(f.modules), nil
}
func (f *fakeDriver) launch(ctx, mod uintptr, name string, a launchArgs) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.launches++
	if f.launchStarted != nil {
		close(f.launchStarted)
		<-f.launchRelease
	}
	if f.launchErr != nil {
		return f.launchErr
	}
	n := a.n
	size := 8
	if a.f32 {
		size = 4
	}
	read := func(p uint64) float64 {
		b := f.lookup(ctx, p, size)
		if a.f32 {
			return float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
		}
		return math.Float64frombits(binary.LittleEndian.Uint64(b))
	}
	write := func(p uint64, v float64) {
		b := f.lookup(ctx, p, size)
		if a.f32 {
			binary.LittleEndian.PutUint32(b, math.Float32bits(float32(v)))
		} else {
			binary.LittleEndian.PutUint64(b, math.Float64bits(v))
		}
	}
	for i := 0; i < n; i++ {
		yp := a.y + uint64(i*a.ys*size)
		xp := a.x + uint64(i*a.xs*size)
		switch name {
		case "axpy_f32", "axpy_f64":
			write(yp, read(yp)+a.alpha*read(xp))
		case "scale_f32", "scale_f64":
			write(yp, a.alpha*read(yp))
		case "copy_f32", "copy_f64":
			write(yp, read(xp))
		default:
			return errors.New("unexpected kernel name")
		}
	}
	return nil
}

// reduce simulates the driver-visible grid and scalar ABI. It deliberately
// does not substitute for testing the actual shared-memory PTX tree.
func (f *fakeDriver) reduce(ctx, mod uintptr, name string, a reductionArgs) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reductionLaunches++
	f.reductionArgs = append(f.reductionArgs, a)
	if f.reductionErr != nil {
		return f.reductionErr
	}
	if a.n <= 0 || a.blocks < 1 || a.blocks > maxReductionBlocks || mod == 0 {
		return errors.New("invalid reduction geometry")
	}
	// Operations with underscores need the final underscore split.
	idx := strings.LastIndex(name, "_")
	if idx < 0 {
		return errors.New("invalid reduction name")
	}
	op, dtype := name[:idx], name[idx+1:]
	inSize := 8
	if dtype == "f32" {
		inSize = 4
	} else if dtype != "f64" {
		return errors.New("invalid reduction dtype")
	}
	outSize := 8
	if op == "dot" || op == "sum" {
		outSize = inSize
	}
	read := func(p uint64) float64 {
		b := f.lookup(ctx, p, inSize)
		if inSize == 4 {
			return float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
		}
		return math.Float64frombits(binary.LittleEndian.Uint64(b))
	}
	round := func(v float64) float64 {
		if outSize == 4 {
			return float64(float32(v))
		}
		return v
	}
	for block := 0; block < a.blocks; block++ {
		// Model the same logical lane ownership and tree, including grid-stride
		// loops, so tests catch incorrect block counts and scratch offsets.
		var partial [reductionThreads]float64
		combine := func(x, y float64) float64 {
			if op == "abs_max" {
				if math.IsNaN(x) || math.IsNaN(y) {
					return math.NaN()
				}
				return max(x, y)
			}
			return round(x + y)
		}
		for lane := 0; lane < reductionThreads; lane++ {
			for i := block*reductionThreads + lane; i < a.n; i += a.blocks * reductionThreads {
				v := read(a.x + uint64(i*a.xs*inSize))
				switch op {
				case "dot":
					v = round(v * read(a.y+uint64(i*a.ys*inSize)))
				case "sum":
				case "abs_sum", "abs_max":
					v = math.Abs(v)
				case "scaled_square":
					v /= a.scale
					v *= v
				default:
					return errors.New("unexpected reduction kernel " + name)
				}
				partial[lane] = combine(partial[lane], v)
			}
		}
		for step := reductionThreads / 2; step > 0; step /= 2 {
			for lane := 0; lane < step; lane++ {
				partial[lane] = combine(partial[lane], partial[lane+step])
			}
		}
		b := f.lookup(ctx, a.out+uint64(block*outSize), outSize)
		if outSize == 4 {
			binary.LittleEndian.PutUint32(b, math.Float32bits(float32(partial[0])))
		} else {
			binary.LittleEndian.PutUint64(b, math.Float64bits(partial[0]))
		}
	}
	return nil
}

var _ driverAPI = (*fakeDriver)(nil)
