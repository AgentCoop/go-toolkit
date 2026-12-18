package stream

import (
	"context"

	"go-toolkit/compute/memory"
)

// Factory is an optional asynchronous execution capability of an opened
// device. The runtime owns returned streams and closes them before the device.
type Factory interface {
	NewStream(context.Context) (Stream, error)
}

// Stream is a provider-side ordered queue. The runtime serializes submission,
// marker creation, dependencies, synchronization and close on each stream.
// Different streams may execute concurrently.
type Stream interface {
	// Submit accepts a trusted callback. A software stream schedules it with
	// nil as the native queue; a native stream invokes it inline with its
	// borrowed queue so the callback can enqueue native operations.
	// Once admitted, the callback must run or report a deferred execution
	// error through the stream. It must not be invoked after Close returns.
	Submit(func(native Stream) error) error

	// Record inserts an event after all preceding operations.
	Record() (Event, error)

	// WaitEvent inserts a dependency on an already recorded event without
	// waiting on the calling thread. Closing the event later must not
	// invalidate this dependency.
	WaitEvent(Event) error

	// Synchronize drains submitted operations without destroying the stream.
	Synchronize() error

	// Close drains submitted operations and destroys the stream.
	Close() error
}

// TransferStream is an optional capability for asynchronous byte copies.
// Upload must snapshot src before returning. Download completes dst when a
// subsequent event on this stream completes, or when the stream drains.
// Implementations retain staging storage until native work completes.
type TransferStream interface {
	Upload(memory.Buffer, int, []byte) error
	Download(memory.Buffer, int, []byte) error
}

// ContextStream optionally supports cancellable queue admission. Accepted
// work retains the same lifetime semantics as Stream.
type ContextStream interface {
	SubmitContext(context.Context, func(native Stream) error) error
	RecordContext(context.Context) (Event, error)
	WaitEventContext(context.Context, Event) error
}

// QueueStats reports the software queue's admission and drain counters.
// Completed includes markers and tasks skipped after a deferred error.
type QueueStats struct {
	Accepted, Completed        uint64
	Pending, Running, Capacity int
}
type Statistics interface{ QueueStats() QueueStats }
