// Package graph builds immutable computation DAGs and executes their commands
// on streams of one exact opened device.
package graph

import (
	"context"
	"errors"
	"fmt"

	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

var (
	ErrInvalidGraph   = errors.New("compute/graph: invalid graph")
	ErrInvalidNode    = errors.New("compute/graph: invalid or foreign node")
	ErrInvalidCommand = errors.New("compute/graph: invalid command")
	ErrInvalidAccess  = errors.New("compute/graph: invalid or unknown access")
	ErrInvalidOptions = errors.New("compute/graph: invalid compile options")
	ErrBusy           = errors.New("compute/graph: executable already running")
	ErrClosed         = errors.New("compute/graph: executable closed")
)

type AccessMode uint8

const (
	Read AccessMode = iota + 1
	Write
	ReadWrite
)

// Access describes the complete borrowed footprint and how a command uses it.
type Access struct {
	Region view.Region
	Mode   AccessMode
}

func (a Access) valid() bool {
	return a.Region.Valid() && a.Mode >= Read && a.Mode <= ReadWrite
}
func (a Access) conflicts(b Access) bool {
	return (a.Mode != Read || b.Mode != Read) && a.Region.Overlaps(b.Region)
}

type SubmitFunc func(context.Context, *compute.Stream) error

// Command is a trusted asynchronous submission. Nil Accesses means unknown
// and is rejected; a non-nil empty slice explicitly declares no memory access.
// Submit must use only the supplied stream and declared memory, must not
// block on graph completion, and must not mutate hidden shared host state.
// Validate is optional, side-effect-free preflight only. Closure bindings
// must remain stable for the graph's lifetime.
type Command struct {
	Name     string
	Accesses []Access
	Validate func(context.Context, *compute.Execution) error
	Submit   SubmitFunc
}

func (c Command) validate() error {
	if c.Name == "" || c.Submit == nil {
		return ErrInvalidCommand
	}
	if c.Accesses == nil {
		return ErrInvalidAccess
	}
	for i, a := range c.Accesses {
		if !a.valid() {
			return fmt.Errorf("%w: access %d", ErrInvalidAccess, i)
		}
	}
	return nil
}

func protect(fn func() error) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("compute/graph: callback panic: %v", p)
		}
	}()
	return fn()
}
