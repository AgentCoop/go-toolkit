//go:build !linux || !cuda || !cgo

package vulkancuda

func importBuffer(uintptr, int, uint64, uint64, uint64, bool) (*Buffer, error) {
	return nil, ErrUnavailable
}
func importSemaphore(uintptr, int) (*Semaphore, error) { return nil, ErrUnavailable }
func destroyBuffer(*Buffer) error                      { return ErrUnavailable }
func destroySemaphore(*Semaphore) error                { return ErrUnavailable }
func semaphoreOp(*Semaphore, uintptr, bool) error      { return ErrUnavailable }

func retainPrimary(int) (*PrimaryContext, error) { return nil, ErrUnavailable }
func releasePrimary(int) error                   { return ErrUnavailable }
func newStream(uintptr) (*Stream, error)         { return nil, ErrUnavailable }
func waitStream(*Stream) error                   { return ErrUnavailable }
func closeStream(*Stream) error                  { return ErrUnavailable }
