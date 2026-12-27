package serial

import (
	"fmt"

	"go-toolkit/lang/funcopt"
)

// Parity selects the UART parity bit.
type Parity uint8

const (
	NoParity Parity = iota
	OddParity
	EvenParity
	MarkParity
	SpaceParity
)

// StopBits selects the number of UART stop bits.
type StopBits uint8

const (
	OneStopBit StopBits = iota
	TwoStopBits
)

// Options configures a serial connection. Open defaults to 115200 baud, 8N1.
type Options struct {
	baudRate      int
	dataBits      int
	parity        Parity
	stopBits      StopBits
	exclusive     bool
	initialStatus *modemStatus
}

type modemStatus struct{ dtr, rts bool }

// WithBaudRate sets the UART line speed in bits per second.
func (Options) WithBaudRate(rate int) funcopt.Option[Options] {
	return func(o *Options) { o.baudRate = rate }
}

// WithDataBits sets the number of data bits (5–8).
func (Options) WithDataBits(bits int) funcopt.Option[Options] {
	return func(o *Options) { o.dataBits = bits }
}

// WithParity selects the UART parity mode.
func (Options) WithParity(parity Parity) funcopt.Option[Options] {
	return func(o *Options) { o.parity = parity }
}

// WithStopBits selects one or two stop bits.
func (Options) WithStopBits(bits StopBits) funcopt.Option[Options] {
	return func(o *Options) { o.stopBits = bits }
}

// WithExclusive controls the operating system's exclusive-open mode.
// It is enabled by default.
func (Options) WithExclusive(enabled bool) funcopt.Option[Options] {
	return func(o *Options) { o.exclusive = enabled }
}

// WithInitialStatusBits explicitly sets DTR and RTS on open. Without this
// option the driver controls the initial line state.
func (Options) WithInitialStatusBits(dtr, rts bool) funcopt.Option[Options] {
	return func(o *Options) { o.initialStatus = &modemStatus{dtr, rts} }
}

func resolveOptions(opts ...funcopt.Option[Options]) (Options, error) {
	o := Options{baudRate: 115200, dataBits: 8, exclusive: true}
	for _, opt := range opts {
		if opt == nil {
			return o, fmt.Errorf("nil serial option")
		}
		opt(&o)
	}
	switch {
	case o.baudRate <= 0 || uint64(o.baudRate) > uint64(^uint32(0)):
		return o, fmt.Errorf("invalid serial baud rate: %d", o.baudRate)
	case o.dataBits < 5 || o.dataBits > 8:
		return o, fmt.Errorf("invalid serial data bits: %d", o.dataBits)
	case o.parity > SpaceParity:
		return o, fmt.Errorf("invalid serial parity: %d", o.parity)
	case o.stopBits > TwoStopBits:
		return o, fmt.Errorf("invalid serial stop bits: %d", o.stopBits)
	}
	return o, nil
}
