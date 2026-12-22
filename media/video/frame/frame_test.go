package frame

import (
	"testing"
	"time"
)

func TestLayout(t *testing.T) {
	f, err := New(18, 12, NV12)
	if err != nil || len(f.Data) != 324 || f.Planes[1].Offset != 216 || f.Validate() != nil {
		t.Fatal(f, err)
	}
	f.Planes[1].Offset = 1
	if f.Validate() == nil {
		t.Fatal("overlap accepted")
	}
	if _, err = New(5, 2, I420); err == nil {
		t.Fatal("odd chroma accepted")
	}
	p, err := WrapPacked(3, 2, 16, RGBA, make([]byte, 28), time.Second)
	if err != nil || len(p.Row(0, 1)) != 12 {
		t.Fatal(err)
	}
	c := p.Clone()
	c.Data[0] = 42
	if p.Data[0] != 0 {
		t.Fatal("aliased")
	}
}
