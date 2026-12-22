package cpu

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/descriptor"
	"go-toolkit/compute/dispatch"
	op "go-toolkit/compute/ops/media"
	"go-toolkit/compute/view"
	"go-toolkit/media/video/convert"
	"go-toolkit/media/video/frame"
)

func registerMedia(r *dispatch.Registry) error {
	f := op.Kernel(func(ctx context.Context, _ compute.KernelContext, d, x view.Vector[uint8], s op.Spec) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		src, ok := x.ContiguousData()
		if !ok {
			return view.ErrNotContiguous
		}
		dst, ok := d.ContiguousData()
		if !ok {
			return view.ErrNotContiguous
		}
		fr, err := frame.WrapPacked(s.Width, s.Height, s.Width*4, s.Source, src, 0)
		if err != nil {
			return err
		}
		if s.Width != s.OutWidth || s.Height != s.OutHeight {
			fr, err = convert.ScaleRGB(fr, s.OutWidth, s.OutHeight)
			if err != nil {
				return err
			}
		}
		fr, err = convert.FromRGB(fr, s.Destination)
		if err != nil {
			return err
		}
		copy(dst, fr.Data)
		return nil
	})
	return registerPair(r, numericKey[uint8](descriptor.Strided), op.Ops.Sync, op.Ops.Async, f)
}
