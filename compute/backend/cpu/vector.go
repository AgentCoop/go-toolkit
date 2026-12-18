package cpu

import (
	"context"
	"math"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// Poll cancellation at bounded intervals; each chunk runs inline. In-place
// kernels may have changed a prefix when cancellation is observed.
const vectorChunk = 4096

func blocks(ctx context.Context, n int, fn func(lo, hi int)) error {
	if n == 0 {
		return ctx.Err()
	}
	for lo := 0; lo < n; {
		if err := ctx.Err(); err != nil {
			return err
		}
		hi := lo + min(vectorChunk, n-lo)
		fn(lo, hi)
		lo = hi
	}
	return nil
}

// CPU kernels are trusted implementations: operator wrappers validate shape,
// device ownership, bounds and aliasing before resolving and invoking them.
func axpy[T vector.Number](ctx context.Context, _ compute.KernelContext, y, x view.Vector[T], alpha T, workers int) error {
	n := y.Len()
	yd, yo := y.HostStorage()
	xd, xo := x.HostStorage()
	ys, xs := y.Stride(), x.Stride()
	if ys == 1 && xs == 1 {
		yy, xx := yd[yo:yo+n], xd[xo:xo+n]
		return elementwiseBlocks(ctx, n, workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				yy[i] += alpha * xx[i]
			}
		})
	}
	return elementwiseBlocks(ctx, n, workers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			yd[yo+i*ys] += alpha * xd[xo+i*xs]
		}
	})
}

func scale[T vector.Number](ctx context.Context, _ compute.KernelContext, x view.Vector[T], alpha T, workers int) error {
	n := x.Len()
	data, off := x.HostStorage()
	stride := x.Stride()
	if stride == 1 {
		values := data[off : off+n]
		return elementwiseBlocks(ctx, n, workers, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				values[i] *= alpha
			}
		})
	}
	return elementwiseBlocks(ctx, n, workers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			data[off+i*stride] *= alpha
		}
	})
}

func copyVector[T vector.Number](ctx context.Context, _ compute.KernelContext, dst, src view.Vector[T], workers int) error {
	n := dst.Len()
	dd, do := dst.HostStorage()
	sd, so := src.HostStorage()
	ds, ss := dst.Stride(), src.Stride()
	if ds == 1 && ss == 1 {
		d, s := dd[do:do+n], sd[so:so+n]
		return elementwiseBlocks(ctx, n, workers, func(lo, hi int) { copy(d[lo:hi], s[lo:hi]) })
	}
	return elementwiseBlocks(ctx, n, workers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dd[do+i*ds] = sd[so+i*ss]
		}
	})
}

func dotKernel[T vector.Number](conj bool) vector.DotKernel[T] {
	return func(ctx context.Context, _ compute.KernelContext, x, y view.Vector[T]) (T, error) {
		var sum T
		n := x.Len()
		xd, xo := x.HostStorage()
		yd, yo := y.HostStorage()
		xs, ys := x.Stride(), y.Stride()
		if xs == 1 && ys == 1 {
			xx, yy := xd[xo:xo+n], yd[yo:yo+n]
			err := blocks(ctx, n, func(lo, hi int) {
				if conj {
					for i := lo; i < hi; i++ {
						sum += conjugate(xx[i]) * yy[i]
					}
				} else {
					for i := lo; i < hi; i++ {
						sum += xx[i] * yy[i]
					}
				}
			})
			if err != nil {
				var zero T
				return zero, err
			}
			return sum, nil
		}
		err := blocks(ctx, n, func(lo, hi int) {
			if conj {
				for i := lo; i < hi; i++ {
					sum += conjugate(xd[xo+i*xs]) * yd[yo+i*ys]
				}
			} else {
				for i := lo; i < hi; i++ {
					sum += xd[xo+i*xs] * yd[yo+i*ys]
				}
			}
		})
		if err != nil {
			var zero T
			return zero, err
		}
		return sum, nil
	}
}

func conjugate[T vector.Number](x T) T {
	switch v := any(x).(type) {
	case complex64:
		return any(complex(real(v), -imag(v))).(T)
	case complex128:
		return any(complex(real(v), -imag(v))).(T)
	default:
		return x
	}
}

// magnitude gives NaN precedence over Inf for complex values as well.
func magnitude[T vector.Number](x T) float64 {
	switch v := any(x).(type) {
	case float32:
		return math.Abs(float64(v))
	case float64:
		return math.Abs(v)
	case complex64:
		a, b := float64(real(v)), float64(imag(v))
		if math.IsNaN(a) || math.IsNaN(b) {
			return math.NaN()
		}
		return math.Hypot(a, b)
	case complex128:
		a, b := real(v), imag(v)
		if math.IsNaN(a) || math.IsNaN(b) {
			return math.NaN()
		}
		return math.Hypot(a, b)
	default:
		panic("cpu: unsupported vector scalar")
	}
}

type normKind uint8

const (
	norm1 normKind = iota
	norm2
	normInf
)

// scaledSquares accumulates a real-component sum of squares. Complex
// components enter separately, avoiding premature rounding of individual
// tiny complex magnitudes or overflow from forming squared components.
type scaledSquares struct {
	scale, squares float64
	nan, infinite  bool
}

func (s *scaledSquares) add(a float64) {
	a = math.Abs(a)
	if math.IsNaN(a) {
		s.nan = true
		return
	}
	if math.IsInf(a, 1) {
		s.infinite = true
		return
	}
	if a == 0 {
		return
	}
	if a > s.scale {
		q := s.scale / a
		s.squares = 1 + s.squares*q*q
		s.scale = a
	} else {
		q := a / s.scale
		s.squares += q * q
	}
}

func (s scaledSquares) result() float64 {
	if s.nan {
		return math.NaN()
	}
	if s.infinite {
		return math.Inf(1)
	}
	return s.scale * math.Sqrt(s.squares)
}

func addComponents[T vector.Number](s *scaledSquares, x T) {
	switch v := any(x).(type) {
	case float32:
		s.add(float64(v))
	case float64:
		s.add(v)
	case complex64:
		s.add(float64(real(v)))
		s.add(float64(imag(v)))
	case complex128:
		s.add(real(v))
		s.add(imag(v))
	default:
		panic("cpu: unsupported vector scalar")
	}
}

func normKernel[T vector.Number](kind normKind) vector.NormKernel[T] {
	return func(ctx context.Context, _ compute.KernelContext, x view.Vector[T]) (float64, error) {
		data, off := x.HostStorage()
		stride := x.Stride()
		if kind == norm2 {
			var s scaledSquares
			err := blocks(ctx, x.Len(), func(lo, hi int) {
				for i := lo; i < hi; i++ {
					addComponents(&s, data[off+i*stride])
				}
			})
			if err != nil {
				return 0, err
			}
			return s.result(), nil
		}
		var result float64
		var nan bool
		err := blocks(ctx, x.Len(), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				a := magnitude(data[off+i*stride])
				if math.IsNaN(a) {
					nan = true
					continue
				}
				if kind == norm1 {
					result += a
				} else {
					result = max(result, a)
				}
			}
		})
		if err != nil {
			return 0, err
		}
		if nan {
			return math.NaN(), nil
		}
		return result, nil
	}
}
