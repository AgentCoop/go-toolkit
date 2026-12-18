// Package transfer explicitly moves data between host slices and device
// storage. Native scalar representation is used; no dtype conversion.
package transfer

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/memory"
	"go-toolkit/compute/view"
	"runtime"
	"unsafe"
)

// Upload copies a host slice into a contiguous device vector.
func Upload[T view.Scalar](ctx context.Context, dst view.Vector[T], src []T) error {
	if len(src) != dst.Len() {
		return memory.ErrBounds
	}
	if dst.Buffer() == nil {
		return view.ErrHostAccess
	}
	if !dst.IsContiguous() {
		return view.ErrNotContiguous
	}
	err := dst.Buffer().Write(ctx, dst.Offset()*view.DTypeOf[T]().Size(), bytes(src))
	runtime.KeepAlive(src)
	return err
}

// Download copies a contiguous device vector into a host slice.
func Download[T view.Scalar](ctx context.Context, dst []T, src view.Vector[T]) error {
	if len(dst) != src.Len() {
		return memory.ErrBounds
	}
	if src.Buffer() == nil {
		return view.ErrHostAccess
	}
	if !src.IsContiguous() {
		return view.ErrNotContiguous
	}
	err := src.Buffer().Read(ctx, src.Offset()*view.DTypeOf[T]().Size(), bytes(dst))
	runtime.KeepAlive(dst)
	return err
}

func bytes[T view.Scalar](s []T) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*view.DTypeOf[T]().Size())
}

// UploadAsync snapshots src and submits a copy into a contiguous vector.
func UploadAsync[T view.Scalar](ctx context.Context, s *compute.Stream, dst view.Vector[T], src []T) error {
	if len(src) != dst.Len() {
		return memory.ErrBounds
	}
	if dst.Buffer() == nil {
		return view.ErrHostAccess
	}
	if !dst.IsContiguous() {
		return view.ErrNotContiguous
	}
	err := dst.Buffer().WriteAsync(ctx, s, dst.Offset()*view.DTypeOf[T]().Size(), bytes(src))
	runtime.KeepAlive(src)
	return err
}

// DownloadAsync submits a copy into dst. Wait for a later event on s (or
// synchronize/close s) before accessing dst. GPU-side dependencies alone
// do not publish staged download data into the host slice.
func DownloadAsync[T view.Scalar](ctx context.Context, s *compute.Stream, dst []T, src view.Vector[T]) error {
	if len(dst) != src.Len() {
		return memory.ErrBounds
	}
	if src.Buffer() == nil {
		return view.ErrHostAccess
	}
	if !src.IsContiguous() {
		return view.ErrNotContiguous
	}
	err := src.Buffer().ReadAsync(ctx, s, src.Offset()*view.DTypeOf[T]().Size(), bytes(dst))
	runtime.KeepAlive(dst)
	return err
}
