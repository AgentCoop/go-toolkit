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
	mu                  sync.Mutex
	cond                *sync.Cond
	jobs                []softwareJob
	head, count         int
	accepted, completed uint64
	running             int
	space               chan struct{}
	closing             bool
	done                chan struct{}
	err                 error
}

func newSoftwareQueue(capacity int) *softwareQueue {
	if capacity <= 0 {
		capacity = defaultQueueCapacity
	}
	q := &softwareQueue{done: make(chan struct{}), space: make(chan struct{}), jobs: make([]softwareJob, capacity)}
	q.cond = sync.NewCond(&q.mu)
	go q.work()
	return q
}
func (q *softwareQueue) push(ctx context.Context, j softwareJob) error {
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		q.mu.Lock()
		if q.closing {
			q.mu.Unlock()
			return stream.ErrClosed
		}
		if q.count < len(q.jobs) {
			if err := ctx.Err(); err != nil {
				q.mu.Unlock()
				return err
			}
			q.jobs[(q.head+q.count)%len(q.jobs)] = j
			q.count++
			q.accepted++
			q.cond.Signal()
			q.mu.Unlock()
			return nil
		}
		space := q.space
		q.mu.Unlock()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-space:
		}
	}
}
func (q *softwareQueue) work() {
	defer close(q.done)
	for {
		q.mu.Lock()
		for q.count == 0 && !q.closing {
			q.cond.Wait()
		}
		if q.count == 0 && q.closing {
			q.mu.Unlock()
			return
		}
		j := q.jobs[q.head]
		q.jobs[q.head] = softwareJob{}
		q.head = (q.head + 1) % len(q.jobs)
		wasFull := q.count == len(q.jobs)
		q.count--
		q.running = 1
		if wasFull && !q.closing {
			close(q.space)
			q.space = make(chan struct{})
		}
		q.mu.Unlock()
		if j.marker != nil {
			j.marker(q.err)
		} else if q.err == nil {
			q.err = runSoftwareJob(j.run)
		}
		q.mu.Lock()
		q.running = 0
		q.completed++
		q.mu.Unlock()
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
	if !q.closing {
		q.closing = true
		close(q.space)
		q.cond.Signal()
	}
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
	return &cpuStream{dev: d, queue: newSoftwareQueue(d.queueCapacity)}, nil
}

func (s *cpuStream) Submit(fn func(stream.Stream) error) error {
	return s.SubmitContext(context.Background(), fn)
}
func (s *cpuStream) SubmitContext(ctx context.Context, fn func(stream.Stream) error) error {
	return s.queue.push(ctx, softwareJob{run: func() error { return fn(nil) }})
}
func (s *cpuStream) Record() (stream.Event, error) { return s.RecordContext(context.Background()) }
func (s *cpuStream) RecordContext(ctx context.Context) (stream.Event, error) {
	e := &cpuEvent{dev: s.dev, done: make(chan struct{})}
	if err := s.queue.push(ctx, softwareJob{marker: func(err error) { e.result = err; close(e.done) }}); err != nil {
		return nil, err
	}
	return e, nil
}
func (s *cpuStream) WaitEvent(event stream.Event) error {
	return s.WaitEventContext(context.Background(), event)
}
func (s *cpuStream) WaitEventContext(ctx context.Context, event stream.Event) error {
	e, ok := event.(*cpuEvent)
	if !ok || e == nil || e.dev != s.dev {
		return stream.ErrForeignEvent
	}
	if e.closed.Load() {
		return stream.ErrClosed
	}
	return s.queue.push(ctx, softwareJob{run: func() error { <-e.done; return e.result }})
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

var _ stream.ContextStream = (*cpuStream)(nil)

func (s *cpuStream) QueueStats() stream.QueueStats {
	q := s.queue
	q.mu.Lock()
	defer q.mu.Unlock()
	return stream.QueueStats{Accepted: q.accepted, Completed: q.completed, Pending: q.count, Running: q.running, Capacity: len(q.jobs)}
}

var _ stream.Statistics = (*cpuStream)(nil)
