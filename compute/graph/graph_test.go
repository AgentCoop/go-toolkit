package graph_test

import (
	"context"
	"errors"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/device"
	"go-toolkit/compute/graph"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func execCPU(t *testing.T) *compute.Execution {
	t.Helper()
	rt, err := compute.New(context.Background(), compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	check(t, err)
	t.Cleanup(func() { check(t, rt.Close()) })
	d, err := rt.Open(context.Background(), device.ID{Kind: device.KindCPU, Driver: "go"})
	check(t, err)
	e, err := rt.Execution(d)
	check(t, err)
	return e
}
func vec(t *testing.T, e *compute.Execution, data []float64) view.Vector[float64] {
	t.Helper()
	v, err := view.NewVector(e.Device(), data)
	check(t, err)
	return v
}
func noop(context.Context, *compute.Stream) error           { return nil }
func access(r view.Region, m graph.AccessMode) graph.Access { return graph.Access{Region: r, Mode: m} }
func add(t *testing.T, b *graph.Builder, c graph.Command, after ...graph.NodeID) graph.NodeID {
	t.Helper()
	n, err := b.Add(c, after...)
	check(t, err)
	return n
}
func build(t *testing.T, b *graph.Builder) *graph.Graph {
	t.Helper()
	g, err := b.Build()
	check(t, err)
	return g
}
func compile(t *testing.T, e *compute.Execution, b *graph.Builder, lanes int) *graph.Executable {
	t.Helper()
	x, err := graph.Compile(context.Background(), e, build(t, b), graph.CompileOptions{MaxStreams: lanes})
	check(t, err)
	t.Cleanup(func() { _ = x.Close() })
	return x
}
func TestHazardsAndSnapshots(t *testing.T) {
	e := execCPU(t)
	raw := make([]float64, 8)
	x := vec(t, e, raw[:4])
	y := vec(t, e, raw[2:6])
	z := vec(t, e, raw[6:])
	b := graph.NewBuilder()
	a := add(t, b, graph.Command{Name: "read", Accesses: []graph.Access{access(x.Region(), graph.Read)}, Submit: noop})
	c := add(t, b, graph.Command{Name: "read overlap", Accesses: []graph.Access{access(y.Region(), graph.Read)}, Submit: noop})
	d := add(t, b, graph.Command{Name: "write overlap", Accesses: []graph.Access{access(x.Region(), graph.Write)}, Submit: noop})
	f := add(t, b, graph.Command{Name: "read after write", Accesses: []graph.Access{access(y.Region(), graph.Read)}, Submit: noop})
	h := add(t, b, graph.Command{Name: "write after write", Accesses: []graph.Access{access(y.Region(), graph.Write)}, Submit: noop})
	q := add(t, b, graph.Command{Name: "disjoint", Accesses: []graph.Access{access(z.Region(), graph.Write)}, Submit: noop})
	g := build(t, b)
	for n, want := range map[graph.NodeID][]graph.NodeID{a: nil, c: nil, d: {a, c}, f: {d}, h: {a, c, d, f}, q: nil} {
		got := g.Predecessors(n)
		if len(got) != len(want) || (len(got) > 0 && !reflect.DeepEqual(got, want)) {
			t.Fatalf("%v: %v != %v", n.Index(), got, want)
		}
	}
	g.Nodes()[0] = q
	command, _ := g.Command(d)
	command.Accesses[0].Mode = graph.Read
	after := add(t, b, graph.Command{Name: "new", Accesses: []graph.Access{}, Submit: noop}, q, q)
	next := build(t, b)
	if len(g.Nodes()) != 6 || !reflect.DeepEqual(next.Predecessors(after), []graph.NodeID{q}) {
		t.Fatal("snapshot or duplicate edge")
	}
	if _, err := graph.NewBuilder().Add(graph.Command{Name: "foreign", Accesses: []graph.Access{}, Submit: noop}, a); !errors.Is(err, graph.ErrInvalidNode) {
		t.Fatal(err)
	}
	if _, err := b.Add(graph.Command{Name: "unknown", Submit: noop}); !errors.Is(err, graph.ErrInvalidAccess) {
		t.Fatal(err)
	}
	if _, err := b.Add(graph.Command{Name: "invalid", Accesses: []graph.Access{access(view.Region{}, graph.Read)}, Submit: noop}); !errors.Is(err, graph.ErrInvalidAccess) {
		t.Fatal(err)
	}
}
func TestNumericalReplay(t *testing.T) {
	ctx := context.Background()
	e := execCPU(t)
	for _, lanes := range []int{1, 2} {
		xdata, ydata, result := []float64{1, 2, 3}, []float64{4, 5, 6}, []float64{0}
		x, y, out := vec(t, e, xdata), vec(t, e, ydata), vec(t, e, result)
		ops := vector.Float64()
		b := graph.NewBuilder()
		add(t, b, graph.Command{Name: "scale x", Accesses: []graph.Access{access(x.Region(), graph.ReadWrite)}, Submit: func(c context.Context, s *compute.Stream) error { return ops.ScaleAsync(c, s, x, 2) }})
		add(t, b, graph.Command{Name: "scale y", Accesses: []graph.Access{access(y.Region(), graph.ReadWrite)}, Submit: func(c context.Context, s *compute.Stream) error { return ops.ScaleAsync(c, s, y, 3) }})
		add(t, b, graph.Command{Name: "dot", Accesses: []graph.Access{access(x.Region(), graph.Read), access(y.Region(), graph.Read), access(out.Region(), graph.Write)}, Submit: func(c context.Context, s *compute.Stream) error { return ops.DotAsync(c, s, x, y, out) }})
		ex := compile(t, e, b, lanes)
		if ex.LaneCount() != lanes {
			t.Fatal(ex.LaneCount())
		}
		check(t, ex.Run(ctx))
		if result[0] != 192 {
			t.Fatal(result)
		}
		check(t, ex.Run(ctx))
		if result[0] != 1152 {
			t.Fatal(result)
		}
		check(t, ex.Close())
		if _, err := ex.Submit(ctx); !errors.Is(err, graph.ErrClosed) {
			t.Fatal(err)
		}
	}
}
func TestForkJoinAndBusy(t *testing.T) {
	e := execCPU(t)
	b := graph.NewBuilder()
	started := make(chan struct{}, 2)
	gate := make(chan struct{})
	var released atomic.Bool
	defer func() {
		if released.CompareAndSwap(false, true) {
			close(gate)
		}
	}()
	var completed atomic.Int32
	branch := func(c context.Context, s *compute.Stream) error {
		return s.Submit(c, func(context.Context, compute.KernelContext) error {
			started <- struct{}{}
			<-gate
			completed.Add(1)
			return nil
		})
	}
	a := add(t, b, graph.Command{Name: "left", Accesses: []graph.Access{}, Submit: branch})
	c := add(t, b, graph.Command{Name: "right", Accesses: []graph.Access{}, Submit: branch})
	sentinel := errors.New("join ran before producers")
	add(t, b, graph.Command{Name: "join", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
		return s.Submit(c, func(context.Context, compute.KernelContext) error {
			if completed.Load() != 2 {
				return sentinel
			}
			return nil
		})
	}}, a, c)
	ex := compile(t, e, b, 2)
	r, err := ex.Submit(context.Background())
	check(t, err)
	for i := 0; i < 2; i++ {
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			t.Fatal("branches did not overlap")
		}
	}
	if ready, err := r.Ready(); ready || err != nil {
		t.Fatal(ready, err)
	}
	if _, err := ex.Submit(context.Background()); !errors.Is(err, graph.ErrBusy) {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := r.Wait(canceled); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	released.Store(true)
	close(gate)
	check(t, r.Close())
	if ready, err := r.Ready(); !ready || err != nil {
		t.Fatal(ready, err)
	}
}
func TestPartialAdmissionAndDeferredFailure(t *testing.T) {
	ctx := context.Background()
	e := execCPU(t)
	sentinel := errors.New("test error")
	for _, deferred := range []bool{false, true} {
		b := graph.NewBuilder()
		var count atomic.Int32
		a := add(t, b, graph.Command{Name: "first", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
			err := s.Submit(c, func(context.Context, compute.KernelContext) error {
				count.Add(1)
				if deferred {
					return sentinel
				}
				return nil
			})
			if err != nil {
				return err
			}
			if !deferred {
				return sentinel
			}
			return nil
		}})
		add(t, b, graph.Command{Name: "dependent", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
			return s.Submit(c, func(context.Context, compute.KernelContext) error { count.Add(100); return nil })
		}}, a)
		ex := compile(t, e, b, 2)
		r, err := ex.Submit(ctx)
		if r == nil || (!deferred && !errors.Is(err, sentinel)) || (deferred && err != nil) {
			t.Fatal(r, err)
		}
		if err = r.Close(); !errors.Is(err, sentinel) {
			t.Fatal(err)
		}
		if count.Load() != 1 {
			t.Fatal(count.Load())
		}
	}
}
func TestValidationAndEmpty(t *testing.T) {
	e := execCPU(t)
	other := execCPU(t)
	b := graph.NewBuilder()
	x := vec(t, other, []float64{1})
	add(t, b, graph.Command{Name: "foreign", Accesses: []graph.Access{access(x.Region(), graph.Read)}, Submit: noop})
	if _, err := graph.Compile(context.Background(), e, build(t, b), graph.CompileOptions{}); !errors.Is(err, view.ErrDeviceMismatch) {
		t.Fatal(err)
	}
	ex := compile(t, e, graph.NewBuilder(), 8)
	if ex.LaneCount() != 0 {
		t.Fatal(ex.LaneCount())
	}
	check(t, ex.Run(context.Background()))
}

func TestCancellationDuringAdmission(t *testing.T) {
	e := execCPU(t)
	b := graph.NewBuilder()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var count atomic.Int32
	a := add(t, b, graph.Command{Name: "cancel after admission", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
		err := s.Submit(c, func(context.Context, compute.KernelContext) error { count.Add(1); return nil })
		cancel()
		return err
	}})
	add(t, b, graph.Command{Name: "never admitted", Accesses: []graph.Access{}, Submit: func(context.Context, *compute.Stream) error { count.Add(100); return nil }}, a)
	ex := compile(t, e, b, 1)
	r, err := ex.Submit(ctx)
	if r == nil || !errors.Is(err, context.Canceled) {
		t.Fatal(r, err)
	}
	if err := r.Close(); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if count.Load() != 1 {
		t.Fatal(count.Load())
	}
}

func TestCrossLaneDeferredError(t *testing.T) {
	e := execCPU(t)
	b := graph.NewBuilder()
	sentinel := errors.New("producer error")
	var dependent atomic.Bool
	a := add(t, b, graph.Command{Name: "successful", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
		return s.Submit(c, func(context.Context, compute.KernelContext) error { return nil })
	}})
	c := add(t, b, graph.Command{Name: "failing", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
		return s.Submit(c, func(context.Context, compute.KernelContext) error { return sentinel })
	}})
	add(t, b, graph.Command{Name: "join", Accesses: []graph.Access{}, Submit: func(c context.Context, s *compute.Stream) error {
		return s.Submit(c, func(context.Context, compute.KernelContext) error { dependent.Store(true); return nil })
	}}, a, c)
	ex := compile(t, e, b, 2)
	if err := ex.Run(context.Background()); !errors.Is(err, sentinel) {
		t.Fatal(err)
	}
	// The CPU software stream propagates producer event errors. This behavior
	// must not be assumed for native device status errors.
	if dependent.Load() {
		t.Fatal("CPU consumer executed after producer error")
	}
}

func TestReplayPreflightAndConcurrentClose(t *testing.T) {
	e := execCPU(t)
	b := graph.NewBuilder()
	var invalid atomic.Bool
	sentinel := errors.New("binding invalidated")
	add(t, b, graph.Command{Name: "preflight", Accesses: []graph.Access{}, Submit: noop, Validate: func(context.Context, *compute.Execution) error {
		if invalid.Load() {
			return sentinel
		}
		return nil
	}})
	ex := compile(t, e, b, 1)
	invalid.Store(true)
	if r, err := ex.Submit(context.Background()); r != nil || !errors.Is(err, sentinel) {
		t.Fatal(r, err)
	}
	invalid.Store(false)
	check(t, ex.Run(context.Background()))
	// Concurrent close returns the same result and leaves no streams active.
	done := make(chan error, 2)
	go func() { done <- ex.Close() }()
	go func() { done <- ex.Close() }()
	check(t, <-done)
	check(t, <-done)
}
