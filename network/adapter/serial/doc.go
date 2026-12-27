// Package serial provides a serial-device net.Conn adapter.
//
// Open currently supports Linux systems with termios2 (not ppc64/ppc64le).
// The connection uses the Go runtime I/O poller for absolute read/write
// deadlines and cancellation. Other platforms return errors.ErrUnsupported.
// A serial connection is a raw byte stream; a successful Write means bytes
// were accepted by the driver, not that the remote device acknowledged them.
package serial
