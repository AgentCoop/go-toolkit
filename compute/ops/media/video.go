// Package media defines typed contiguous uint8 video processing operations.
package media

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/internal/execop"
	"go-toolkit/compute/view"
	"go-toolkit/media/video/frame"
)

type Spec struct {
	Width, Height, OutWidth, OutHeight int
	Source, Destination                frame.PixelFormat
}
type Kernel func(context.Context, compute.KernelContext, view.Vector[uint8], view.Vector[uint8], Spec) error

var Ops = execop.DefinePair[Kernel]("media.video", "u8")

func bytes(w, h int, f frame.PixelFormat) int {
	if w <= 0 || h <= 0 || w > frame.MaxDimension || h > frame.MaxDimension {
		return 0
	}
	var n int
	switch f {
	case frame.RGBA, frame.BGRA:
		n = w * h * 4
	case frame.I420, frame.NV12:
		if w%2 != 0 || h%2 != 0 {
			return 0
		}
		n = w * h * 3 / 2
	}
	if n > frame.MaxBytes {
		return 0
	}
	return n
}
func validate(d, x view.Vector[uint8], s Spec) error {
	if s.Source != frame.RGBA && s.Source != frame.BGRA {
		return frame.ErrInvalid
	}
	if bytes(s.Width, s.Height, s.Source) == 0 || bytes(s.OutWidth, s.OutHeight, s.Destination) == 0 || x.Len() != bytes(s.Width, s.Height, s.Source) || d.Len() != bytes(s.OutWidth, s.OutHeight, s.Destination) || x.Stride() != 1 || d.Stride() != 1 {
		return frame.ErrInvalid
	}
	if view.Overlaps(d.Dense(), x.Dense()) {
		return frame.ErrInvalid
	}
	return nil
}

// Transform scales packed RGB and converts to RGBA/BGRA/I420/NV12.
// Backends without a registered kernel return an explicit unsupported error.
func Transform(ctx context.Context, e *compute.Execution, d, x view.Vector[uint8], s Spec) error {
	if err := validate(d, x, s); err != nil {
		return err
	}
	return execop.Invoke(ctx, e, nil, Ops, func(ctx context.Context, k compute.KernelContext, f Kernel) error { return f(ctx, k, d, x, s) }, d, x)
}
func TransformAsync(ctx context.Context, st *compute.Stream, d, x view.Vector[uint8], s Spec) error {
	if st == nil {
		return compute.ErrInvalidExecution
	}
	if err := validate(d, x, s); err != nil {
		return err
	}
	return execop.Invoke(ctx, st.Execution(), st, Ops, func(ctx context.Context, k compute.KernelContext, f Kernel) error { return f(ctx, k, d, x, s) }, d, x)
}
