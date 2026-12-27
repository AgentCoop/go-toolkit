//go:build !linux || ppc64 || ppc64le

package serial

import "errors"

// The Linux implementation requires a pollable tty and termios2. Do not
// silently emulate net.Conn deadlines using relative serial timeouts.
func openDevice(path string, o Options) (connection, error) {
	return nil, errors.ErrUnsupported
}
