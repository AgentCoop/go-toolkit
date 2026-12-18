// Package stream defines device-independent asynchronous execution contracts.
package stream

import (
	"context"
	"errors"
)

var (
	// ErrClosed indicates that a stream or event is no longer usable.
	ErrClosed = errors.New("compute/stream: closed")
	// ErrForeignEvent indicates that an event belongs to another opened device.
	ErrForeignEvent = errors.New("compute/stream: foreign event")
)

// Event is a single-use marker of completion of preceding stream operations.
// Close releases the marker, not the work it represents. Both runtime-owned
// events and provider markers implement this contract. Ready, Wait and Close
// are safe to call concurrently; providers preserve in-flight dependencies.
type Event interface {
	// Ready reports completion without blocking and returns deferred errors.
	Ready() (bool, error)
	// Wait observes completion or cancellation of the wait (not the work).
	Wait(context.Context) error
	// Close releases the event. Previously submitted waits remain valid.
	Close() error
}
