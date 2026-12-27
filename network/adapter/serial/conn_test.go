package serial

import (
	"errors"
	"io"
	"os"
	"testing"

	"go-toolkit/lang/funcopt"
)

func TestOptions(t *testing.T) {
	defaults, err := resolveOptions()
	if err != nil || defaults.baudRate != 115200 || defaults.dataBits != 8 ||
		defaults.parity != NoParity || defaults.stopBits != OneStopBit || !defaults.exclusive {
		t.Fatalf("unexpected defaults: %+v, %v", defaults, err)
	}
	o, err := resolveOptions(Options{}.WithBaudRate(9600), Options{}.WithBaudRate(57600),
		Options{}.WithDataBits(7), Options{}.WithParity(EvenParity), Options{}.WithStopBits(TwoStopBits),
		Options{}.WithExclusive(false), Options{}.WithInitialStatusBits(true, false))
	if err != nil || o.baudRate != 57600 || o.dataBits != 7 || o.parity != EvenParity ||
		o.stopBits != TwoStopBits || o.exclusive || o.initialStatus == nil ||
		!o.initialStatus.dtr || o.initialStatus.rts {
		t.Fatalf("unexpected options: %+v, %v", o, err)
	}
	for _, opt := range []funcopt.Option[Options]{
		nil, Options{}.WithBaudRate(0), Options{}.WithBaudRate(-1), Options{}.WithDataBits(4),
		Options{}.WithDataBits(9), Options{}.WithParity(Parity(255)), Options{}.WithStopBits(StopBits(255)),
	} {
		if _, err := resolveOptions(opt); err == nil {
			t.Fatal("accepted invalid option")
		}
	}
}

func TestEmptyPath(t *testing.T) {
	if _, err := Open("  "); err == nil {
		t.Fatal("accepted empty device path")
	}
	if _, err := Open("unused", Options{}.WithBaudRate(0)); err == nil {
		t.Fatal("accepted invalid baud rate")
	}
}

func TestOpenMissingDevice(t *testing.T) {
	_, err := Open(t.TempDir() + "/missing")
	if !errors.Is(err, os.ErrNotExist) && !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestShortWrite(t *testing.T) {
	c := &Conn{backend: shortWriter{}}
	if n, err := c.Write([]byte{1, 2}); n != 1 || !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("write = %d, %v", n, err)
	}
}

type shortWriter struct{ connection }

func (shortWriter) Write([]byte) (int, error) { return 1, nil }
