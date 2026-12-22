package convert

import (
	"go-toolkit/media/video/frame"
	"testing"
)

func TestConvert(t *testing.T) {
	f, _ := frame.New(2, 2, frame.RGBA)
	for i := 0; i < len(f.Data); i += 4 {
		f.Data[i] = 255
		f.Data[i+3] = 255
	}
	n, err := FromRGB(f, frame.NV12)
	if err != nil {
		t.Fatal(err)
	}
	if n.Data[0] != 63 || n.Data[4] != 102 || n.Data[5] != 240 {
		t.Fatal(n.Data)
	}
	i, err := FromRGB(f, frame.I420)
	if err != nil || i.Data[4] != 102 || i.Data[5] != 240 {
		t.Fatal(i, err)
	}
	s, err := ScaleRGB(f, 5, 3)
	if err != nil || len(s.Data) != 60 || s.Data[56] != 255 {
		t.Fatal(s, err)
	}
}
