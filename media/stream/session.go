// Package stream coordinates a single encoder and bounded live-frame input.
package stream

import (
	"context"
	"errors"
	"fmt"
	"go-toolkit/media/codec/video"
	"go-toolkit/media/metrics"
	"go-toolkit/media/video/frame"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

type Stats struct {
	Submitted, Dropped, Encoded, Packets, Bytes, Reconfigurations uint64
	QueueLatency, EncodeAndDrain, PacketBackpressure              metrics.Snapshot
}
type request struct {
	ctx   context.Context
	cfg   video.Config
	reply chan error
}
type Session struct {
	ctx                                     context.Context
	cancel                                  context.CancelFunc
	factory                                 video.Factory
	mu                                      sync.Mutex
	cfg                                     video.Config
	pending                                 *frame.Frame
	pendingAt                               time.Time
	queueLatency, encodeLatency, packetWait metrics.Histogram
	last                                    time.Duration
	have, finishing, closed                 bool
	err                                     error
	stats                                   Stats
	key                                     atomic.Bool
	wake                                    chan struct{}
	requests                                chan request
	output                                  chan video.Packet
	done                                    chan struct{}
}

// New starts one worker which exclusively owns the encoder. Input is a
// latest-frame mailbox; output is bounded and blocks rather than corrupting
// a predictive stream by silently dropping encoded access units.
func New(parent context.Context, factory video.Factory, cfg video.Config, packetCapacity int) (*Session, error) {
	if factory == nil || packetCapacity < 1 || packetCapacity > 256 {
		return nil, video.ErrInvalid
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if err := parent.Err(); err != nil {
		return nil, err
	}
	e, err := factory(cfg)
	if err != nil {
		return nil, err
	}
	if e == nil {
		return nil, video.ErrInvalid
	}
	ctx, cancel := context.WithCancel(parent)
	s := &Session{ctx: ctx, cancel: cancel, factory: factory, cfg: cfg, wake: make(chan struct{}, 1), requests: make(chan request), output: make(chan video.Packet, packetCapacity), done: make(chan struct{})}
	go s.run(e)
	return s, nil
}
func (s *Session) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}
func (s *Session) submit(f frame.Frame, copyData bool) error {
	if err := f.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.finishing || s.ctx.Err() != nil {
		return video.ErrClosed
	}
	if f.Width != s.cfg.Width || f.Height != s.cfg.Height || f.Format != s.cfg.PixelFormat || s.have && f.PTS <= s.last {
		return video.ErrInvalid
	}
	if copyData {
		f = f.Clone()
	}
	if s.pending != nil {
		s.stats.Dropped++
	}
	s.pending = &f
	s.pendingAt = time.Now()
	s.stats.Submitted++
	s.last = f.PTS
	s.have = true
	s.signal()
	return nil
}

// Submit takes a defensive copy. SubmitOwned transfers exclusive ownership of Data.
func (s *Session) Submit(f frame.Frame) error      { return s.submit(f, true) }
func (s *Session) SubmitOwned(f frame.Frame) error { return s.submit(f, false) }

// Packets must be consumed concurrently during graceful Finish.
func (s *Session) Packets() <-chan video.Packet { return s.output }
func (s *Session) Done() <-chan struct{}        { return s.done }
func (s *Session) Stats() Stats {
	s.mu.Lock()
	stats := s.stats
	s.mu.Unlock()
	stats.QueueLatency = s.queueLatency.Snapshot()
	stats.EncodeAndDrain = s.encodeLatency.Snapshot()
	stats.PacketBackpressure = s.packetWait.Snapshot()
	return stats
}
func (s *Session) Config() video.Config { s.mu.Lock(); defer s.mu.Unlock(); return s.cfg }
func (s *Session) Err() error           { s.mu.Lock(); defer s.mu.Unlock(); return s.err }
func (s *Session) RequestKeyframe()     { s.key.Store(true) }

// Reconfigure may reopen the encoder atomically while preserving monotonically
// increasing input timestamps. Codec changes require a new negotiated session.
func (s *Session) Reconfigure(ctx context.Context, cfg video.Config) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	req := request{ctx: ctx, cfg: cfg, reply: make(chan error, 1)}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-s.done:
		return video.ErrClosed
	case s.requests <- req:
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-s.done:
		select {
		case err := <-req.reply:
			return err
		default:
			return video.ErrClosed
		}
	case err := <-req.reply:
		return err
	}
}

// Finish stops accepting frames, encodes the pending latest frame and drains
// the encoder. The caller must keep reading Packets while waiting.
func (s *Session) Finish(ctx context.Context) error {
	s.mu.Lock()
	s.finishing = true
	s.mu.Unlock()
	s.signal()
	select {
	case <-s.done:
		return s.Err()
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Close aborts input/output and releases the encoder even if a consumer stalls.
func (s *Session) Close() error { s.cancel(); <-s.done; return s.Err() }
func (s *Session) receive(e video.Encoder) (int, error) {
	n := 0
	for {
		p, err := e.Receive(s.ctx)
		if err != nil {
			return n, err
		}
		start := time.Now()
		select {
		case <-s.ctx.Done():
			return n, s.ctx.Err()
		case s.output <- p:
		}
		s.packetWait.Observe(time.Since(start))
		s.mu.Lock()
		s.stats.Packets++
		s.stats.Bytes += uint64(len(p.Data))
		s.mu.Unlock()
		n++
	}
}
func (s *Session) encode(e video.Encoder, f frame.Frame) error {
	if s.key.Swap(false) {
		if err := e.RequestKeyframe(); err != nil {
			return err
		}
	}
	for {
		err := e.Encode(s.ctx, f)
		if err == nil {
			break
		}
		if !errors.Is(err, video.ErrAgain) {
			return err
		}
		n, r := s.receive(e)
		if !errors.Is(r, video.ErrAgain) {
			return r
		}
		if n == 0 {
			return fmt.Errorf("encoder made no progress: %w", video.ErrAgain)
		}
	}
	s.mu.Lock()
	s.stats.Encoded++
	s.mu.Unlock()
	_, err := s.receive(e)
	if errors.Is(err, video.ErrAgain) {
		return nil
	}
	return err
}
func (s *Session) flush(e video.Encoder) error {
	for {
		err := e.Flush(s.ctx)
		if err == nil || errors.Is(err, io.EOF) {
			break
		}
		if !errors.Is(err, video.ErrAgain) {
			return err
		}
		n, r := s.receive(e)
		if errors.Is(r, io.EOF) {
			return nil
		}
		if !errors.Is(r, video.ErrAgain) {
			return r
		}
		if n == 0 {
			return fmt.Errorf("encoder flush made no progress: %w", video.ErrAgain)
		}
	}
	_, err := s.receive(e)
	if errors.Is(err, io.EOF) {
		return nil
	}
	return err
}
func (s *Session) run(e video.Encoder) {
	var failure error
	defer func() {
		err := e.Close()
		if failure == nil {
			failure = err
		}
		if errors.Is(failure, context.Canceled) && s.ctx.Err() != nil {
			failure = nil
		}
		s.mu.Lock()
		s.err = failure
		s.closed = true
		s.pending = nil
		s.mu.Unlock()
		s.cancel()
		close(s.output)
		close(s.done)
	}()
	for {
		select {
		case <-s.ctx.Done():
			failure = s.ctx.Err()
			return
		case req := <-s.requests:
			s.mu.Lock()
			old := s.cfg
			stopping := s.finishing
			s.mu.Unlock()
			if stopping {
				req.reply <- video.ErrClosed
				continue
			}
			if req.ctx.Err() != nil {
				req.reply <- req.ctx.Err()
				continue
			}
			if old.Codec != req.cfg.Codec {
				req.reply <- video.ErrUnsupported
				continue
			}
			err := e.Reconfigure(req.ctx, req.cfg)
			if errors.Is(err, video.ErrUnsupported) {
				replacement, openErr := s.factory(req.cfg)
				if openErr != nil {
					req.reply <- openErr
					continue
				}
				if replacement == nil {
					req.reply <- video.ErrInvalid
					continue
				}
				if req.ctx.Err() != nil || s.ctx.Err() != nil {
					replacement.Close()
					err := req.ctx.Err()
					if err == nil {
						err = s.ctx.Err()
					}
					req.reply <- err
					continue
				}
				// Drain old packets before switching. Never discard a coded dependency.
				if err = s.flush(e); err != nil {
					replacement.Close()
					req.reply <- err
					failure = err
					return
				}
				if err = e.Close(); err != nil {
					replacement.Close()
					req.reply <- err
					failure = err
					return
				}
				e = replacement
			} else if err != nil {
				req.reply <- err
				continue
			}
			s.mu.Lock()
			if s.pending != nil && req.cfg != old {
				s.stats.Dropped++
				s.pending = nil
			}
			s.cfg = req.cfg
			s.stats.Reconfigurations++
			s.mu.Unlock()
			s.key.Store(true)
			req.reply <- nil
		case <-s.wake:
			s.mu.Lock()
			f := s.pending
			at := s.pendingAt
			s.pending = nil
			finish := s.finishing
			s.mu.Unlock()
			if f != nil {
				s.queueLatency.Observe(time.Since(at))
				start := time.Now()
				if err := s.encode(e, *f); err != nil {
					failure = err
					return
				}
				s.encodeLatency.Observe(time.Since(start))
				s.mu.Lock()
				more := s.pending != nil || s.finishing
				s.mu.Unlock()
				if more {
					s.signal()
				}
				continue
			}
			if finish {
				failure = s.flush(e)
				return
			}
		}
	}
}
