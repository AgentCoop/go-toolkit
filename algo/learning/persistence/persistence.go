// Package persistence reads and writes explicitly versioned fitted models.
// The caller selects the concrete destination type. No type registry,
// executable code, training runtime, or device state is serialized.
package persistence

import (
	"encoding"
	"go-toolkit/algo/learning"
	"io"
	"math"
)

const DefaultMaxBytes int64 = 64 << 20

// Save writes a fitted model's versioned representation to w.
func Save(w io.Writer, m encoding.BinaryMarshaler) error {
	if w == nil || m == nil {
		return learning.ErrInvalidOption
	}
	b, err := m.MarshalBinary()
	if err != nil {
		return err
	}
	n, err := w.Write(b)
	if err != nil {
		return err
	}
	if n != len(b) {
		return io.ErrShortWrite
	}
	return nil
}

// Load reads at most maxBytes (zero selects DefaultMaxBytes). Built-in
// model decoders validate state before assigning to the destination.
func Load(r io.Reader, m encoding.BinaryUnmarshaler, maxBytes int64) error {
	if r == nil || m == nil || maxBytes < 0 || maxBytes == math.MaxInt64 {
		return learning.ErrInvalidOption
	}
	if maxBytes == 0 {
		maxBytes = DefaultMaxBytes
	}
	b, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return err
	}
	if int64(len(b)) > maxBytes {
		return learning.ErrDimension
	}
	return m.UnmarshalBinary(b)
}
