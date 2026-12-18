// Package cpu implements portable Go and architecture-specific host kernels.
// It detects usable x86 AVX2/AVX-512 support without external native libraries.
package cpu

import (
	"context"
	"fmt"
	"runtime"
	"sync/atomic"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu/features"
	"go-toolkit/compute/device"
)

const driver = "go"

// Provider discovers one logical local host CPU device and configures queues.
// It may be reused across multiple compute runtimes.
type Provider struct{ queueCapacity int }

// New constructs a portable Go CPU provider without opening any resources.
const defaultQueueCapacity = 1024

func New() *Provider { return &Provider{queueCapacity: defaultQueueCapacity} }

// NewWithQueueCapacity configures the number of pending jobs per CPU stream.
func NewWithQueueCapacity(capacity int) (*Provider, error) {
	if capacity <= 0 {
		return nil, fmt.Errorf("cpu: queue capacity must be positive")
	}
	return &Provider{queueCapacity: capacity}, nil
}

// Name returns the stable driver identifier.
func (*Provider) Name() string { return driver }

// Kind returns the CPU device kind.
func (*Provider) Kind() device.Kind { return device.KindCPU }

func hostInfo() device.Info {
	info := device.Info{
		ID:   device.ID{Kind: device.KindCPU, Driver: driver, Ordinal: 0},
		Name: "Host CPU (" + runtime.GOARCH + ")",
	}
	if features.AVX2() {
		info.Features = append(info.Features, avx2Feature)
	}
	if features.AVX512() {
		info.Features = append(info.Features, avx512Feature)
	}
	return info
}

// Discover reports the local host CPU and detected usable SIMD capabilities.
// Memory capacity is left unknown.
func (*Provider) Discover(ctx context.Context) ([]device.Info, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return []device.Info{hostInfo()}, nil
}

// Open creates an independent logical handle for the discovered CPU.
func (p *Provider) Open(ctx context.Context, id device.ID) (backend.Device, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := id.Validate(); err != nil {
		return nil, err
	}
	info := hostInfo()
	if id != info.ID {
		return nil, fmt.Errorf("%w: %s", backend.ErrDeviceNotFound, id)
	}
	return &Device{info: info, queueCapacity: p.queueCapacity}, nil
}

// Device is a provider-side logical CPU handle. It owns no native resources
// and is closed by the compute runtime, not by numerical kernels.
type Device struct {
	info          device.Info
	closed        atomic.Bool
	queueCapacity int
}

// Info returns detached metadata, including after closure.
func (d *Device) Info() device.Info { return d.info.Clone() }

// Close marks the handle closed. It is idempotent and concurrency-safe.
func (d *Device) Close() error {
	d.closed.Store(true)
	return nil
}

// IsClosed reports whether the provider-side handle was closed.
func (d *Device) IsClosed() bool { return d.closed.Load() }

var (
	_ backend.Provider = (*Provider)(nil)
	_ backend.Device   = (*Device)(nil)
)
