//go:build linux && !ppc64 && !ppc64le

package serial

import (
	"errors"
	"fmt"
	"os"
	"time"

	"golang.org/x/sys/unix"
)

// Open in nonblocking mode so the Go runtime poller handles both I/O
// directions, deadline changes, and cancellation without extra goroutines.
func openDevice(path string, o Options) (connection, error) {
	fd, err := unix.Open(path, unix.O_RDWR|unix.O_NOCTTY|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	owned := false
	exclusive := false
	defer func() {
		if !owned {
			if exclusive {
				_ = unix.IoctlSetInt(fd, unix.TIOCNXCL, 0)
			}
			_ = unix.Close(fd)
		}
	}()
	if o.exclusive {
		if err := unix.IoctlSetInt(fd, unix.TIOCEXCL, 0); err != nil {
			return nil, err
		}
		exclusive = true
	}
	t, err := unix.IoctlGetTermios(fd, unix.TCGETS2)
	if err != nil {
		return nil, err
	}
	// Binary/raw mode: no terminal processing, echo, or software flow control.
	t.Iflag, t.Oflag, t.Lflag = 0, 0, 0
	t.Cflag &^= unix.CSIZE | unix.CSTOPB | unix.PARENB | unix.PARODD | unix.CMSPAR | unix.CRTSCTS | unix.CBAUD | unix.CIBAUD
	t.Cflag |= unix.CLOCAL | unix.CREAD | unix.BOTHER
	t.Cflag |= [...]uint32{unix.CS5, unix.CS6, unix.CS7, unix.CS8}[o.dataBits-5]
	if o.stopBits == TwoStopBits {
		t.Cflag |= unix.CSTOPB
	}
	switch o.parity {
	case OddParity:
		t.Cflag |= unix.PARENB | unix.PARODD
	case EvenParity:
		t.Cflag |= unix.PARENB
	case MarkParity:
		t.Cflag |= unix.PARENB | unix.PARODD | unix.CMSPAR
	case SpaceParity:
		t.Cflag |= unix.PARENB | unix.CMSPAR
	}
	t.Ispeed, t.Ospeed = uint32(o.baudRate), uint32(o.baudRate)
	t.Cc[unix.VMIN], t.Cc[unix.VTIME] = 1, 0
	if err := unix.IoctlSetTermios(fd, unix.TCSETS2, t); err != nil {
		return nil, err
	}
	if o.initialStatus != nil {
		bits, err := unix.IoctlGetInt(fd, unix.TIOCMGET)
		if err != nil {
			return nil, err
		}
		bits &^= unix.TIOCM_DTR | unix.TIOCM_RTS
		if o.initialStatus.dtr {
			bits |= unix.TIOCM_DTR
		}
		if o.initialStatus.rts {
			bits |= unix.TIOCM_RTS
		}
		if err := unix.IoctlSetPointerInt(fd, unix.TIOCMSET, bits); err != nil {
			return nil, err
		}
	}
	file := os.NewFile(uintptr(fd), path)
	if file == nil {
		return nil, fmt.Errorf("cannot create serial file")
	}
	owned = true
	d := &linuxDevice{File: file, exclusive: exclusive}
	// Never return a connection whose underlying file cannot set deadlines.
	if err := file.SetDeadline(time.Time{}); err != nil {
		_ = d.Close()
		return nil, err
	}
	return d, nil
}

type linuxDevice struct {
	*os.File
	exclusive bool
}

func (d *linuxDevice) Close() error {
	// A PTY or another privileged process can hold another descriptor to
	// this device. Explicitly release exclusive mode before closing ours.
	var releaseErr error
	if d.exclusive {
		raw, err := d.SyscallConn()
		if err == nil {
			err = raw.Control(func(fd uintptr) {
				releaseErr = unix.IoctlSetInt(int(fd), unix.TIOCNXCL, 0)
			})
		}
		// Unplugged devices can no longer respond to the ioctl.
		if errors.Is(releaseErr, unix.EIO) || errors.Is(releaseErr, unix.ENODEV) {
			releaseErr = nil
		}
		releaseErr = errors.Join(err, releaseErr)
	}
	return errors.Join(releaseErr, d.File.Close())
}
