package vulkancuda

import (
	"errors"
	"testing"
)

func TestInvalid(t *testing.T) {
	if _, err := ImportBuffer(0, 0, 1, 0, 1, false); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	if _, err := ImportBuffer(1, 0, 1, 1, 1, false); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	if _, err := ImportSemaphore(1, -1); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	var b Buffer
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	var s Semaphore
	if err := s.Wait(0); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
}
