package vulkancuda

import "sync"

// PrimaryContext retains the selected physical CUDA device. Keep it alive
// until all imported buffers, streams and encoders are closed.
type PrimaryContext struct {
	mu      sync.Mutex
	handle  uintptr
	ordinal int
	uuid    [16]byte
}

func RetainPrimary(ordinal int) (*PrimaryContext, error) {
	if ordinal < 0 {
		return nil, ErrInvalid
	}
	return retainPrimary(ordinal)
}
func (c *PrimaryContext) Handle() uintptr { c.mu.Lock(); defer c.mu.Unlock(); return c.handle }
func (c *PrimaryContext) UUID() [16]byte  { return c.uuid }
func (c *PrimaryContext) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle == 0 {
		return nil
	}
	if err := releasePrimary(c.ordinal); err != nil {
		return err
	}
	c.handle = 0
	return nil
}

// Stream is a nonblocking CUDA stream with a reusable completion event.
// Wait records and synchronizes only this stream's preceding work; it does
// not synchronize the shared CUDA context.
type Stream struct {
	mu                     sync.Mutex
	context, handle, event uintptr
}

func NewStream(context uintptr) (*Stream, error) {
	if context == 0 {
		return nil, ErrInvalid
	}
	return newStream(context)
}
func (s *Stream) Handle() uintptr { s.mu.Lock(); defer s.mu.Unlock(); return s.handle }
func (s *Stream) Wait() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return ErrInvalid
	}
	return waitStream(s)
}
func (s *Stream) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return nil
	}
	if err := closeStream(s); err != nil {
		return err
	}
	s.handle, s.event = 0, 0
	return nil
}
