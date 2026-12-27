package serial

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go-toolkit/lang/funcopt"
)

// Conn is a full-duplex serial byte stream. It does not interpret framing,
// messages, or modem control protocols. Its methods may be called concurrently.
type Conn struct {
	path      string
	backend   connection
	closed    atomic.Bool
	closeOnce sync.Once
	closeErr  error
}

type connection interface {
	io.ReadWriteCloser
	SetDeadline(time.Time) error
	SetReadDeadline(time.Time) error
	SetWriteDeadline(time.Time) error
}

var _ net.Conn = (*Conn)(nil)

// Open configures a serial device and returns a connection that owns it.
// See the package documentation for supported platforms.
func Open(path string, opts ...funcopt.Option[Options]) (*Conn, error) {
	if strings.TrimSpace(path) == "" {
		return nil, errors.New("empty serial device path")
	}
	config, err := resolveOptions(opts...)
	if err != nil {
		return nil, err
	}
	backend, err := openDevice(path, config)
	if err != nil {
		return nil, fmt.Errorf("open serial %q: %w", path, err)
	}
	return &Conn{path: path, backend: backend}, nil
}

// Read reads bytes from the device, waiting until data, a deadline or closure.
func (c *Conn) Read(p []byte) (int, error) {
	if c.closed.Load() {
		return 0, net.ErrClosed
	}
	if len(p) == 0 {
		return 0, nil
	}
	n, err := c.backend.Read(p)
	return n, c.normalize(err)
}

// Write writes bytes to the device. A partial write returns an error.
func (c *Conn) Write(p []byte) (int, error) {
	if c.closed.Load() {
		return 0, net.ErrClosed
	}
	if len(p) == 0 {
		return 0, nil
	}
	n, err := c.backend.Write(p)
	if n < len(p) && err == nil {
		err = io.ErrShortWrite
	}
	return n, c.normalize(err)
}

// Close releases the device and unblocks pending I/O. It is idempotent.
func (c *Conn) Close() error {
	c.closeOnce.Do(func() {
		c.closed.Store(true)
		c.closeErr = c.backend.Close()
	})
	return c.closeErr
}

// Addr identifies a serial endpoint by its device path.
type Addr string

func (Addr) Network() string  { return "serial" }
func (a Addr) String() string { return string(a) }

// LocalAddr returns the device path.
func (c *Conn) LocalAddr() net.Addr { return Addr(c.path) }

// RemoteAddr also returns the device path; serial has no remote network address.
func (c *Conn) RemoteAddr() net.Addr { return Addr(c.path) }

// SetDeadline sets the absolute read and write deadlines. Zero clears them.
func (c *Conn) SetDeadline(t time.Time) error {
	if c.closed.Load() {
		return net.ErrClosed
	}
	return c.normalize(c.backend.SetDeadline(t))
}

// SetReadDeadline sets an absolute deadline for pending and future reads.
func (c *Conn) SetReadDeadline(t time.Time) error {
	if c.closed.Load() {
		return net.ErrClosed
	}
	return c.normalize(c.backend.SetReadDeadline(t))
}

// SetWriteDeadline sets an absolute deadline for pending and future writes.
func (c *Conn) SetWriteDeadline(t time.Time) error {
	if c.closed.Load() {
		return net.ErrClosed
	}
	return c.normalize(c.backend.SetWriteDeadline(t))
}

func (c *Conn) normalize(err error) error {
	if err != nil && (c.closed.Load() || errors.Is(err, os.ErrClosed)) {
		return net.ErrClosed
	}
	return err
}
