package cpu

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/stream"
)

func TestCPUStreamFactory(t *testing.T) {
	ctx := context.Background()
	dev := &Device{info: hostInfo()}
	defer dev.Close()
	a, err := dev.NewStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := dev.NewStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	gate := make(chan struct{})
	defer func() {
		select {
		case <-gate:
		default:
			close(gate)
		}
	}()
	var order []int
	if err = a.Submit(func(native stream.Stream) error {
		if native != nil {
			return errors.New("unexpected native queue")
		}
		<-gate
		order = append(order, 1)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	e, err := a.Record()
	if err != nil {
		t.Fatal(err)
	}
	ready, err := e.Ready()
	if err != nil || ready {
		t.Fatalf("Ready=%v,%v", ready, err)
	}
	wait, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	if err = e.Wait(wait); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Wait=%v", err)
	}
	if err = b.WaitEvent(e); err != nil {
		t.Fatal(err)
	}
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
	if err = b.Submit(func(stream.Stream) error { order = append(order, 2); return nil }); err != nil {
		t.Fatal(err)
	}
	close(gate)
	if err = b.Synchronize(); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(order, []int{1, 2}) {
		t.Fatalf("order=%v", order)
	}
	if err = a.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err = a.Record(); !errors.Is(err, stream.ErrClosed) {
		t.Fatalf("closed queue: %v", err)
	}
	if err = dev.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err = dev.NewStream(ctx); !errors.Is(err, backend.ErrClosed) {
		t.Fatalf("closed device: %v", err)
	}
}

func TestCPUStreamDeferredFailure(t *testing.T) {
	ctx := context.Background()
	dev := &Device{info: hostInfo()}
	defer dev.Close()
	q, err := dev.NewStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	failure := errors.New("task failed")
	if err = q.Submit(func(stream.Stream) error { return failure }); err != nil {
		t.Fatal(err)
	}
	ran := false
	if err = q.Submit(func(stream.Stream) error { ran = true; return nil }); err != nil {
		t.Fatal(err)
	}
	e, err := q.Record()
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if err = e.Wait(ctx); !errors.Is(err, failure) {
		t.Fatalf("deferred event error: %v", err)
	}
	if err = q.Close(); !errors.Is(err, failure) {
		t.Fatalf("close error: %v", err)
	}
	if ran {
		t.Fatal("task ran after failure")
	}
}

func TestQueueCapacityCancellation(t *testing.T) {
	q := newSoftwareQueue(1)
	gate := make(chan struct{})
	started := make(chan struct{})
	defer q.close()
	defer close(gate)
	ctx := context.Background()
	if err := q.push(ctx, softwareJob{run: func() error { close(started); <-gate; return nil }}); err != nil {
		t.Fatal(err)
	}
	<-started
	if err := q.push(ctx, softwareJob{run: func() error { return nil }}); err != nil {
		t.Fatal(err)
	}
	wait, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	if err := q.push(wait, softwareJob{run: func() error { return nil }}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("queue admission: %v", err)
	}
}
