// Package cuda implements synchronous and stream-based CUDA Driver API execution. It loads
// the installed NVIDIA driver at runtime and does not require the toolkit
// or a GPU to compile the Go package.
package cuda

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/device"
	"go-toolkit/compute/memory"
)

// Provider discovers CUDA devices. Constructing it performs no native work.
type Provider struct {
	api           driverAPI
	portableOnly  bool
	memoryOptions *MemoryOptions
}

// New selects compatible optimized modules automatically.
func New() *Provider { return &Provider{api: platformDriver()} }

// NewPortable uses only the baseline PTX modules, even when optimized
// variants are eligible. Useful for comparing implementations and debugging.
func NewPortable() *Provider { return &Provider{api: platformDriver(), portableOnly: true} }

// NewWithMemoryOptions configures the managed caches and per-stream staging limits.
func NewWithMemoryOptions(options MemoryOptions) (*Provider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	return &Provider{api: platformDriver(), memoryOptions: &options}, nil
}
func (*Provider) Name() string      { return driverName }
func (*Provider) Kind() device.Kind { return device.KindCUDA }

func infoFor(ordinal int, g gpuInfo) device.Info {
	info := device.Info{ID: device.ID{Kind: device.KindCUDA, Driver: driverName, Ordinal: ordinal}, Name: g.name, Vendor: "NVIDIA", CapacityBytes: g.capacity,
		Features: []device.Feature{device.Feature(fmt.Sprintf("cuda.cc%d.%d", g.major, g.minor))}}
	if g.driverAPIVersion > 0 {
		info.Features = append(info.Features, device.Feature(fmt.Sprintf("cuda.api%d.%d", g.driverAPIVersion/1000, (g.driverAPIVersion%1000)/10)))
	}
	if portableVector.compatible(g) {
		info.Features = append(info.Features, vectorPTX)
	}
	if numericalModule.compatible(g) {
		info.Features = append(info.Features, numericalPTX)
	}
	if warpReduction.compatible(g) {
		info.Features = append(info.Features, warpReductionPTX)
	}
	return info
}
func (p *Provider) driver() driverAPI {
	if p.api != nil {
		return p.api
	}
	return platformDriver()
}
func (p *Provider) Discover(ctx context.Context) ([]device.Info, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	a := p.driver()
	if err := a.init(); err != nil {
		return nil, fmt.Errorf("%w: %w", backend.ErrUnavailable, err)
	}
	n, err := a.count()
	if err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, fmt.Errorf("%w: negative device count", backend.ErrUnavailable)
	}
	result := make([]device.Info, 0, n)
	for i := 0; i < n; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		g, err := a.info(i)
		if err != nil {
			return nil, err
		}
		result = append(result, infoFor(i, g))
	}
	return result, nil
}
func (p *Provider) Open(ctx context.Context, id device.ID) (backend.Device, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := id.Validate(); err != nil {
		return nil, err
	}
	if id.Kind != device.KindCUDA || id.Driver != driverName {
		return nil, fmt.Errorf("%w: %s", backend.ErrDeviceNotFound, id)
	}
	a := p.driver()
	if err := a.init(); err != nil {
		return nil, fmt.Errorf("%w: %w", backend.ErrUnavailable, err)
	}
	n, err := a.count()
	if err != nil {
		return nil, err
	}
	if id.Ordinal >= n {
		return nil, fmt.Errorf("%w: %s", backend.ErrDeviceNotFound, id)
	}
	g, err := a.info(id.Ordinal)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	handle, err := a.create(id.Ordinal)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, errors.Join(err, a.destroy(handle))
	}
	options := DefaultMemoryOptions()
	if p.memoryOptions != nil {
		options = *p.memoryOptions
	}
	return &Device{api: a, handle: handle, gpu: g, portableOnly: p.portableOnly, info: infoFor(id.Ordinal, g),
		memoryOptions: options, cache: deviceCache{limit: options.DeviceCacheBytes}, pinned: pinnedCache{limit: options.PinnedCacheBytes}}, nil
}

// Device owns a private CUDA context. Native calls are serialized under mu;
// each call restores the previous OS-thread context before returning.
type Device struct {
	graphs             map[*VectorGraph]struct{}
	mu                 sync.Mutex
	api                driverAPI
	handle             uintptr
	syncQueue          uintptr
	memoryOptions      MemoryOptions
	cache              deviceCache
	pinned             pinnedCache
	vectorModule       loadedPTX
	numericalModule    loadedPTX
	numericalStatus    uint64
	reductionModule    loadedPTX
	gpu                gpuInfo
	portableOnly       bool
	reductionWorkspace uint64
	extremaWorkspace   uint64
	triangularStatus   uint64
	failedStaging      []*stagedTransfer
	info               device.Info
	closed             bool
	closeErr           error
}

func (d *Device) Info() device.Info { return d.info.Clone() }
func (d *Device) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return d.closeErr
	}
	d.closed = true
	// Destroying the context releases all associated modules and device
	// allocations. For exceptional stream errors, attempt a context-wide
	// drain before freeing host staging still potentially owned by DMA.
	var stagingErr error
	if len(d.failedStaging) != 0 {
		if api, ok := d.api.(streamDriver); ok {
			stagingErr = api.syncContext(d.handle)
			if stagingErr == nil {
				stagingErr = finishTransfers(d.failedStaging, false)
				d.failedStaging = nil
			}
		}
	}
	var graphErr error
	for g := range d.graphs {
		graphErr = errors.Join(graphErr, g.closeLocked(false))
	}
	var queueErr error
	if d.syncQueue != 0 {
		queueErr = d.api.(streamDriver).destroyStream(d.handle, d.syncQueue)
		d.syncQueue = 0
	}
	// Cached device blocks are owned by the context. Pinned memory is not.
	var poolErr error
	if api, ok := d.api.(transferDriver); ok {
		poolErr = d.pinned.trim(api, d.handle)
	}
	destroyErr := d.api.destroy(d.handle)
	if destroyErr == nil {
		d.cache = deviceCache{}
	}
	if destroyErr == nil && len(d.failedStaging) != 0 {
		// Only after successful destruction is the failed context no longer
		// able to reference these host allocations.
		for _, t := range d.failedStaging {
			stagingErr = errors.Join(stagingErr, t.finishAfterContext())
		}
		d.failedStaging = nil
	}
	d.closeErr = errors.Join(stagingErr, graphErr, queueErr, poolErr, destroyErr)
	return d.closeErr
}

func (d *Device) Allocate(ctx context.Context, size int) (memory.Buffer, error) {
	if err := memory.CheckRange(size, 0, 0); err != nil {
		return nil, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, backend.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	b := &buffer{dev: d, size: size}
	if size != 0 {
		ptr, err := d.allocBufferLocked(size)
		if err != nil {
			return nil, err
		}
		b.ptr = ptr
	}
	return b, nil
}

type buffer struct {
	dev      *Device
	size     int
	ptr      uint64
	closed   bool
	closeErr error
}

func (b *buffer) Size() int { return b.size }
func (b *buffer) IsClosed() bool {
	b.dev.mu.Lock()
	defer b.dev.mu.Unlock()
	return b.closed || b.dev.closed
}
func (b *buffer) Close() error {
	d := b.dev
	d.mu.Lock()
	defer d.mu.Unlock()
	if b.closed {
		return b.closeErr
	}
	b.closed = true
	if !d.closed && b.size != 0 {
		b.closeErr = d.retireBufferLocked(b.ptr, b.size)
	}
	return b.closeErr
}
func (b *buffer) Read(ctx context.Context, offset int, dst []byte) error {
	return b.transfer(ctx, offset, dst, false)
}
func (b *buffer) Write(ctx context.Context, offset int, src []byte) error {
	return b.transfer(ctx, offset, src, true)
}
func (b *buffer) transfer(ctx context.Context, offset int, data []byte, write bool) error {
	if err := memory.CheckRange(b.size, offset, len(data)); err != nil {
		return err
	}
	d := b.dev
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || b.closed {
		return memory.ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(data) == 0 {
		return nil
	}
	if write {
		return d.api.write(d.handle, b.ptr+uint64(offset), data)
	}
	return d.api.read(d.handle, b.ptr+uint64(offset), data)
}

var (
	_ backend.Provider = (*Provider)(nil)
	_ backend.Device   = (*Device)(nil)
	_ memory.Allocator = (*Device)(nil)
	_ memory.Buffer    = (*buffer)(nil)
)

// synchronousQueueLocked returns a private nonblocking queue. Drivers that
// only implement the legacy synchronous seam retain their original behavior.
func (d *Device) synchronousQueueLocked() (uintptr, error) {
	api, ok := d.api.(streamDriver)
	if !ok {
		return 0, nil
	}
	if d.syncQueue == 0 {
		h, err := api.createStream(d.handle)
		if err != nil {
			return 0, err
		}
		d.syncQueue = h
	}
	return d.syncQueue, nil
}
func (d *Device) waitQueueLocked(queue uintptr) error {
	if queue == 0 {
		return nil
	}
	return d.api.(streamDriver).syncStream(d.handle, queue)
}
