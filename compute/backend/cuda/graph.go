package cuda

import (
	"context"
	"errors"

	"go-toolkit/compute"
	"go-toolkit/compute/backend"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

type graphNode struct {
	function uintptr
	args     launchArgs
}
type graphDriver interface {
	buildGraph(ctx, queue uintptr, nodes []graphNode) (uintptr, error)
	launchGraph(ctx, g, queue uintptr) error
	destroyGraph(ctx, g uintptr) error
}

// GraphCommand describes a supported capture-safe vector operation with
// fixed operands and coefficient. It cannot contain transfers or user callbacks.
type GraphCommand[T realNumber] struct {
	name  string
	y, x  view.Vector[T]
	alpha T
}

func GraphAXPY[T realNumber](y, x view.Vector[T], alpha T) GraphCommand[T] {
	return GraphCommand[T]{"axpy", y, x, alpha}
}
func GraphScale[T realNumber](x view.Vector[T], alpha T) GraphCommand[T] {
	return GraphCommand[T]{"scale", x, x, alpha}
}

// VectorGraph owns a native executable graph bound to an exact CUDA context.
// Borrowed buffers must remain live; Launch rechecks them. Device shutdown
// destroys surviving graphs after draining its streams. Close is idempotent.
type VectorGraph struct {
	self     *VectorGraph
	dev      *Device
	device   *compute.Device
	api      graphDriver
	handle   uintptr
	buffers  []*buffer
	closed   bool
	closeErr error
}

// PrepareVectorGraph captures a restricted sequence of vector kernels on a
// private stream. Module and function loading occur before capture. Requires
// a driver exporting the optional graph instantiation API.
func PrepareVectorGraph[T realNumber](ctx context.Context, e *compute.Execution, commands ...GraphCommand[T]) (*VectorGraph, error) {
	if ctx == nil {
		return nil, compute.ErrInvalidContext
	}
	if e == nil || e.Device() == nil {
		return nil, compute.ErrInvalidExecution
	}
	if len(commands) == 0 {
		return nil, compute.ErrNilKernel
	}
	for _, c := range commands {
		if c.name != "axpy" && c.name != "scale" {
			return nil, compute.ErrNilKernel
		}
		if err := c.y.ValidateFor(e); err != nil {
			return nil, err
		}
		if err := c.x.ValidateFor(e); err != nil {
			return nil, err
		}
		if c.y.Len() != c.x.Len() {
			return nil, vector.ErrLengthMismatch
		}
		if c.y.MaySelfOverlap() {
			return nil, vector.ErrOverlappingOutput
		}
		if c.y.Alias(c.x) == view.MayOverlap {
			return nil, vector.ErrAliasing
		}
	}
	var graph *VectorGraph
	err := e.Run(ctx, func(ctx context.Context, k compute.KernelContext) error {
		d, ok := k.Device().(*Device)
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		api, ok := d.api.(graphDriver)
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		fd, ok := d.api.(functionDriver)
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		sd, ok := d.api.(streamDriver)
		if !ok {
			return backend.ErrUnsupportedCapability
		}
		type pair struct{ y, x *buffer }
		pairs := make([]pair, len(commands))
		for i, c := range commands {
			yr, err := k.Buffer(c.y.Buffer())
			if err != nil {
				return err
			}
			xr, err := k.Buffer(c.x.Buffer())
			if err != nil {
				return err
			}
			y, yok := yr.(*buffer)
			x, xok := xr.(*buffer)
			if !yok || !xok || y.dev != d || x.dev != d {
				return memory.ErrInvalidBuffer
			}
			pairs[i] = pair{y, x}
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		if d.closed {
			return memory.ErrClosed
		}
		if err := d.loadModuleLocked(&d.vectorModule, portableVector); err != nil {
			return err
		}
		size := view.DTypeOf[T]().Size()
		suffix := "_f64"
		if size == 4 {
			suffix = "_f32"
		}
		nodes := make([]graphNode, 0, len(commands))
		buffers := make([]*buffer, 0, 2*len(commands))
		for i, c := range commands {
			y, x := pairs[i].y, pairs[i].x
			if y.closed || x.closed {
				return memory.ErrClosed
			}
			if c.y.Len() == 0 {
				continue
			}
			fn, err := d.functionLocked(fd, &d.vectorModule, c.name+suffix)
			if err != nil {
				return err
			}
			nodes = append(nodes, graphNode{fn, launchArgs{n: c.y.Len(), ys: c.y.Stride(), xs: c.x.Stride(), y: y.ptr + uint64(c.y.Offset()*size), x: x.ptr + uint64(c.x.Offset()*size), alpha: float64(c.alpha), f32: size == 4}})
			buffers = append(buffers, y, x)
		}
		if len(nodes) == 0 {
			return compute.ErrNilKernel
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		q, err := sd.createStream(d.handle)
		if err != nil {
			return err
		}
		h, err := api.buildGraph(d.handle, q, nodes)
		queueErr := sd.destroyStream(d.handle, q)
		if err != nil || queueErr != nil {
			if h != 0 {
				err = errors.Join(err, api.destroyGraph(d.handle, h))
			}
			return errors.Join(err, queueErr)
		}
		if h == 0 {
			return backend.ErrUnsupportedCapability
		}
		graph = &VectorGraph{dev: d, device: e.Device(), api: api, handle: h, buffers: buffers}
		graph.self = graph
		if d.graphs == nil {
			d.graphs = make(map[*VectorGraph]struct{})
		}
		d.graphs[graph] = struct{}{}
		return nil
	})
	return graph, err
}

// Launch submits the complete graph as a single native stream operation.
func (g *VectorGraph) Launch(ctx context.Context, s *compute.Stream) error {
	if g == nil || g.self != g || g.dev == nil || s == nil || s.Device() != g.device {
		return compute.ErrForeignDevice
	}
	return s.Submit(ctx, func(_ context.Context, k compute.KernelContext) error {
		q, ok := k.NativeStream().(*nativeStream)
		if !ok || q.dev != g.dev {
			return backend.ErrUnsupportedCapability
		}
		d := g.dev
		d.mu.Lock()
		defer d.mu.Unlock()
		if d.closed || g.closed {
			return memory.ErrClosed
		}
		for _, b := range g.buffers {
			if b.closed {
				return memory.ErrClosed
			}
		}
		return g.api.launchGraph(d.handle, g.handle, q.handle)
	})
}
func (g *VectorGraph) closeLocked(wait bool) error {
	if g.closed {
		return g.closeErr
	}
	g.closed = true
	var err error
	if wait {
		err = g.dev.api.(streamDriver).syncContext(g.dev.handle)
	}
	g.closeErr = errors.Join(err, g.api.destroyGraph(g.dev.handle, g.handle))
	delete(g.dev.graphs, g)
	g.buffers = nil
	return g.closeErr
}
func (g *VectorGraph) Close() error {
	if g == nil || g.dev == nil {
		return nil
	}
	if g.self != g {
		return compute.ErrForeignDevice
	}
	g.dev.mu.Lock()
	defer g.dev.mu.Unlock()
	return g.closeLocked(true)
}
