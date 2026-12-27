# Serial byte streams

`go-toolkit/network/serial` adapts a serial device to Go's `net.Conn`.
It can be used with framed protocols, protobuf, TLS over a trusted serial
link, or a connection manager without giving the adapter any knowledge of
the protocol.

```go
import "go-toolkit/network/serial"

conn, err := serial.Open("/dev/ttyACM0",
    serial.Options{}.WithBaudRate(115200),
)
if err != nil {
    return err
}
defer conn.Close()
```

Defaults: **115200 baud, 8N1**, raw binary mode, no hardware or software
flow control, and OS exclusive-open mode. DTR/RTS are left at the driver's
initial state unless explicitly configured with `WithInitialStatusBits`.
Opening some physical UARTs can change modem control lines and reset a
connected board; use the documented settings for your hardware.

### Connection semantics

- Read and Write are safe to call concurrently. A Write reports partial
  progress on failure.
- Deadlines are absolute and persistent. They affect pending and future I/O
  and can be cleared with a zero time.
- Close is idempotent and interrupts blocked reads and writes.
- Disconnected devices report an I/O error or EOF; a deadline error matches
  `os.ErrDeadlineExceeded`. Explicitly closed connections report
  `net.ErrClosed`.
- Serial has no remote network address: both addresses contain the device path.
- A successful Write means acceptance by the local driver, not physical
  delivery, and not an application-level acknowledgement.

### Platform support

Linux with termios2 (not ppc64/ppc64le). The tty is opened nonblocking and
managed by Go's I/O poller. Other platforms return
`errors.ErrUnsupported` rather than silently ignoring deadlines.
The Linux tests use kernel pseudoterminals and do not require hardware
or external tools.

```sh
go test -race ./network/serial
```
