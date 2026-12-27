//go:build linux && !ppc64 && !ppc64le

package serial

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// A kernel pseudoterminal provides a real tty without hardware, socat or root.
func newPTY(t *testing.T) (*os.File, string) {
	t.Helper()
	fd, err := unix.Open("/dev/ptmx", unix.O_RDWR|unix.O_NOCTTY|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		t.Skipf("PTY unavailable: %v", err)
	}
	master := os.NewFile(uintptr(fd), "/dev/ptmx")
	t.Cleanup(func() { _ = master.Close() })
	if err := unix.IoctlSetPointerInt(fd, unix.TIOCSPTLCK, 0); err != nil {
		t.Fatal(err)
	}
	number, err := unix.IoctlGetInt(fd, unix.TIOCGPTN)
	if err != nil {
		t.Fatal(err)
	}
	return master, fmt.Sprintf("/dev/pts/%d", number)
}

func openPTY(t *testing.T) (*Conn, *os.File) {
	t.Helper()
	peer, path := newPTY(t)
	c, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c, peer
}

func checkTimeout(t *testing.T, err error) {
	t.Helper()
	var ne net.Error
	if !errors.Is(err, os.ErrDeadlineExceeded) || !errors.As(err, &ne) || !ne.Timeout() {
		t.Fatalf("expected deadline error, got %v", err)
	}
}

func TestBinaryRoundTrip(t *testing.T) {
	c, peer := openPTY(t)
	if c.LocalAddr().Network() != "serial" || c.LocalAddr().String() != c.RemoteAddr().String() {
		t.Fatalf("unexpected serial addresses: %v, %v", c.LocalAddr(), c.RemoteAddr())
	}
	if err := c.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := peer.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	data := []byte{0, 1, 3, 10, 13, 17, 19, 127, 128, 255}
	for _, pair := range []struct {
		w io.Writer
		r io.Reader
	}{{c, peer}, {peer, c}} {
		if n, err := pair.w.Write(data); err != nil || n != len(data) {
			t.Fatalf("write %d: %v", n, err)
		}
		got := make([]byte, len(data))
		if _, err := io.ReadFull(pair.r, got); err != nil || !bytes.Equal(got, data) {
			t.Fatalf("read %x: %v", got, err)
		}
	}
	if n, err := c.Read(nil); n != 0 || err != nil {
		t.Fatalf("empty read = %d, %v", n, err)
	}
	if n, err := c.Write(nil); n != 0 || err != nil {
		t.Fatalf("empty write = %d, %v", n, err)
	}
}

func TestAbsoluteDeadlineAndRecovery(t *testing.T) {
	c, peer := openPTY(t)
	if err := c.SetReadDeadline(time.Now().Add(200 * time.Millisecond)); err != nil {
		t.Fatal(err)
	}
	if _, err := peer.Write([]byte{1}); err != nil {
		t.Fatal(err)
	}
	var buf [1]byte
	if _, err := c.Read(buf[:]); err != nil {
		t.Fatal(err)
	}
	// The deadline applies to every subsequent read until cleared, not
	// a new relative timeout starting on each Read.
	time.Sleep(220 * time.Millisecond)
	start := time.Now()
	_, err := c.Read(buf[:])
	checkTimeout(t, err)
	if elapsed := time.Since(start); elapsed >= 150*time.Millisecond {
		t.Fatalf("expired absolute deadline waited %s", elapsed)
	}
	if err := c.SetReadDeadline(time.Time{}); err != nil {
		t.Fatal(err)
	}
	if _, err := peer.Write([]byte{2}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Read(buf[:]); err != nil || buf[0] != 2 {
		t.Fatalf("read after clear: %v %v", buf, err)
	}
}

func TestPendingReadDeadline(t *testing.T) {
	c, _ := openPTY(t)
	done := make(chan error, 1)
	go func() { _, err := c.Read(make([]byte, 1)); done <- err }()
	time.Sleep(20 * time.Millisecond)
	if err := c.SetReadDeadline(time.Now().Add(40 * time.Millisecond)); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		checkTimeout(t, err)
	case <-time.After(time.Second):
		t.Fatal("pending read not interrupted")
	}
}

func TestBlockedWriteDeadline(t *testing.T) {
	c, _ := openPTY(t)
	// The peer never reads: the kernel tty buffer must eventually fill.
	data := make([]byte, 2<<20)
	done := make(chan error, 1)
	go func() {
		n, err := c.Write(data)
		if n == len(data) {
			done <- fmt.Errorf("unexpected complete write")
			return
		}
		done <- err
	}()
	time.Sleep(20 * time.Millisecond)
	if err := c.SetWriteDeadline(time.Now().Add(50 * time.Millisecond)); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		checkTimeout(t, err)
	case <-time.After(time.Second):
		t.Fatal("pending write not interrupted")
	}
	if err := c.SetWriteDeadline(time.Time{}); err != nil {
		t.Fatal(err)
	}
}

func TestCloseUnblocksIO(t *testing.T) {
	c, _ := openPTY(t)
	results := make(chan error, 2)
	go func() { _, err := c.Read(make([]byte, 1)); results <- err }()
	go func() { _, err := c.Write(make([]byte, 2<<20)); results <- err }()
	time.Sleep(20 * time.Millisecond)
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := c.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	closed := make(chan struct{})
	go func() { wg.Wait(); close(closed) }()
	for i := 0; i < 2; i++ {
		select {
		case err := <-results:
			if !errors.Is(err, net.ErrClosed) {
				t.Fatalf("close error: %v", err)
			}
		case <-time.After(time.Second):
			t.Fatal("close did not unblock I/O")
		}
	}
	select {
	case <-closed:
	case <-time.After(time.Second):
		t.Fatal("Close blocked")
	}
	if err := c.SetDeadline(time.Time{}); !errors.Is(err, net.ErrClosed) {
		t.Fatal(err)
	}
}

func TestExclusiveReopen(t *testing.T) {
	_, path := newPTY(t)
	c, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	duplicate, err := Open(path)
	if err == nil {
		_ = duplicate.Close()
		if os.Geteuid() != 0 {
			t.Fatal("exclusive open allowed duplicate")
		}
	} else if !errors.Is(err, unix.EBUSY) {
		t.Fatal(err)
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(path)
	if err != nil {
		t.Fatalf("reopen after close: %v", err)
	}
	defer reopened.Close()
}

func TestPeerDisconnect(t *testing.T) {
	c, peer := openPTY(t)
	_ = peer.Close()
	if err := c.SetReadDeadline(time.Now().Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Read(make([]byte, 1)); err == nil || errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("expected immediate peer-disconnect error, got %v", err)
	}
}

func TestRejectRegularFile(t *testing.T) {
	path := t.TempDir() + "/file"
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if c, err := Open(path); err == nil {
		_ = c.Close()
		t.Fatal("opened non-tty")
	}
}

func TestConfiguredMode(t *testing.T) {
	_, path := newPTY(t)
	c, err := Open(path, Options{}.WithBaudRate(57600), Options{}.WithExclusive(false))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	inspect, err := unix.Open(path, unix.O_RDWR|unix.O_NOCTTY|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer unix.Close(inspect)
	term, err := unix.IoctlGetTermios(inspect, unix.TCGETS2)
	if err != nil {
		t.Fatal(err)
	}
	if term.Ispeed != 57600 || term.Ospeed != 57600 || term.Cflag&unix.CSIZE != unix.CS8 ||
		term.Cflag&(unix.PARENB|unix.CSTOPB|unix.CRTSCTS) != 0 ||
		term.Iflag != 0 || term.Oflag != 0 || term.Lflag != 0 ||
		term.Cc[unix.VMIN] != 1 || term.Cc[unix.VTIME] != 0 {
		t.Fatalf("unexpected tty configuration: %+v", term)
	}
}

func TestSetDeadlineBothDirections(t *testing.T) {
	c, peer := openPTY(t)
	if err := c.SetDeadline(time.Now().Add(-time.Second)); err != nil {
		t.Fatal(err)
	}
	_, err := c.Read(make([]byte, 1))
	checkTimeout(t, err)
	_, err = c.Write([]byte{1})
	checkTimeout(t, err)
	if err := c.SetDeadline(time.Time{}); err != nil {
		t.Fatal(err)
	}
	if err := peer.SetReadDeadline(time.Now().Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Write([]byte{3}); err != nil {
		t.Fatal(err)
	}
	var data [1]byte
	if _, err := io.ReadFull(peer, data[:]); err != nil || data[0] != 3 {
		t.Fatalf("write recovery: %v, %v", data, err)
	}
}

func TestFailedConfigurationReleasesDevice(t *testing.T) {
	_, path := newPTY(t)
	// Pseudoterminals do not normally implement physical DTR/RTS controls.
	c, err := Open(path, Options{}.WithInitialStatusBits(true, true))
	if err == nil {
		_ = c.Close()
		t.Skip("PTY supports DTR/RTS")
	}
	c, err = Open(path)
	if err != nil {
		t.Fatalf("failed open left device locked: %v", err)
	}
	defer c.Close()
}
