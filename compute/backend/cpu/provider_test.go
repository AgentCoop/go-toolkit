package cpu_test

import (
	"context"
	"errors"
	"sync"
	"testing"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
)

func TestProviderLifecycle(t *testing.T) {
	ctx := context.Background()
	p := cpu.New()
	id := device.ID{Kind: device.KindCPU, Driver: "go"}
	infos, err := p.Discover(ctx)
	if err != nil || len(infos) != 1 || infos[0].ID != id {
		t.Fatalf("Discover = %v, %v", infos, err)
	}
	d1, err := p.Open(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := p.Open(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	defer d2.Close()
	if d1 == d2 || d1.Info().ID != id {
		t.Fatal("expected independent opened handles")
	}
	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := d1.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if !d1.(*cpu.Device).IsClosed() || d2.(*cpu.Device).IsClosed() || d1.Info().ID != id {
		t.Fatal("invalid provider-side handle lifecycle")
	}
	_, err = p.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go", Ordinal: 1})
	if !errors.Is(err, backend.ErrDeviceNotFound) {
		t.Fatalf("unknown ordinal error = %v", err)
	}
	_, err = p.Open(ctx, device.ID{})
	if !errors.Is(err, device.ErrInvalidID) {
		t.Fatalf("malformed ID error = %v", err)
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := p.Discover(c); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled Discover error = %v", err)
	}
	if _, err := p.Open(c, id); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled Open error = %v", err)
	}
}
