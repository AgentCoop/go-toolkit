package cpu

import (
	"context"
	"fmt"
	"sync"

	"go-toolkit/compute/backend"
	"go-toolkit/compute/stream"
)

// A software queue uses one worker per stream; CPU kernels retain their own
// chunk parallelism. The first execution error is sticky and skips later work.
type softwareJob struct {
	run    func() error
	marker func(error)
}
type softwareQueue struct {
	mu      sync.Mutex
	cond    *sync.Cond
	jobs    []softwareJob
	closing bool
	done    chan struct{}
	err     error
}

func newSoftwareQueue() *softwareQueue {
	q := &softwareQueue{done: make(chan struct{})}
	q.cond = sync.NewCond(&q.mu)
	go q.work()
	return q
}
func (q *softwareQueue) push(j softwareJob) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closing {
		return stream.ErrClosed
	}
	q.jobs = append(q.jobs, j)
	q.cond.Signal()
	return nil
}
func (q *softwareQueue) work() {
	defer close(q.done)
	for {
		q.mu.Lock()
		for len(q.jobs) == 0 && !q.closing {
			q.cond.Wait()
		}
		if len(q.jobs) == 0 && q.closing {
			q.mu.Unlock()
			return
		}
		j := q.jobs[0]
		q.jobs[0] = softwareJob{}
		q.jobs = q.jobs[1:]
		if len(q.jobs) == 0 {
			q.jobs = nil
		}
		q.mu.Unlock()
		if j.marker != nil {
			j.marker(q.err)
			continue
		}
		if q.err == nil {
			q.err = runSoftwareJob(j.run)
		}
	}
}
func runSoftwareJob(fn func() error) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("compute: asynchronous kernel panic: %v", p)
		}
	}()
	return fn()
}
func (q *softwareQueue) close() error {
	q.mu.Lock()
	q.closing = true
	q.cond.Signal()
	q.mu.Unlock()
	<-q.done
	return q.err
}

// cpuStream owns one ordered software queue on an exact opened CPU device.
type cpuStream struct {
	dev   *Device
	queue *softwareQueue
}

// NewStream implements the same optional queue factory as native devices.
func (d *Device) NewStream(ctx context.Context) (stream.Stream, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.IsClosed() {
		return nil, backend.ErrClosed
	}
	return &cpuStream{dev: d, queue: newSoftwareQueue()}, nil
}

func (s *cpuStream) Submit(fn func(stream.Stream) error) error {
	return s.queue.push(softwareJob{run: func() error { return fn(nil) }})
}
func (s *cpuStream) Record() (stream.Event, error) {
	e := &cpuEvent{dev: s.dev, done: make(chan struct{})}
	if err := s.queue.push(softwareJob{marker: func(err error) { e.result = err; close(e.done) }}); err != nil {
		return nil, err
	}
	return e, nil
}
func (s *cpuStream) WaitEvent(event stream.Event) error {
	e, ok := event.(*cpuEvent)
	if !ok || e == nil || e.dev != s.dev {
		return stream.ErrForeignEvent
	}
	if e.closed.Load() {
		return stream.ErrClosed
	}
	// An admitted dependency retains the marker even after its owner closes it.
	return s.queue.push(softwareJob{run: func() error { <-e.done; return e.result }})
}
func (s *cpuStream) Synchronize() error {
	e, err := s.Record()
	if err != nil {
		return err
	}
	defer e.Close()
	return e.Wait(context.Background())
}
func (s *cpuStream) Close() error { return s.queue.close() }

var _ stream.Factory = (*Device)(nil)
var _ stream.Stream = (*cpuStream)(nil)
