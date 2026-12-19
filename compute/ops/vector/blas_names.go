package vector

import (
	"context"
	"go-toolkit/compute"
	"go-toolkit/compute/view"
)

// SCAL is the classical BLAS name for Scale.
func (o Operations[T]) SCAL(c context.Context, e *compute.Execution, x view.Vector[T], a T) error {
	return o.Scale(c, e, x, a)
}
func (o Operations[T]) SCALAsync(c context.Context, s *compute.Stream, x view.Vector[T], a T) error {
	return o.ScaleAsync(c, s, x, a)
}

// NRM2 is the BLAS Euclidean norm; the Go API returns float64.
func (o Operations[T]) NRM2(c context.Context, e *compute.Execution, x view.Vector[T]) (float64, error) {
	return o.Norm2(c, e, x)
}
func (o Operations[T]) NRM2Async(c context.Context, s *compute.Stream, x view.Vector[T], out view.Vector[float64]) error {
	return o.Norm2Async(c, s, x, out)
}

// DOTU and DOTC are the unconjugated and conjugated products respectively.
func (o Operations[T]) DOTU(c context.Context, e *compute.Execution, x, y view.Vector[T]) (T, error) {
	return o.Dot(c, e, x, y)
}
func (o Operations[T]) DOTUAsync(c context.Context, s *compute.Stream, x, y, out view.Vector[T]) error {
	return o.DotAsync(c, s, x, y, out)
}
func (o Operations[T]) DOTC(c context.Context, e *compute.Execution, x, y view.Vector[T]) (T, error) {
	return o.DotConj(c, e, x, y)
}
func (o Operations[T]) DOTCAsync(c context.Context, s *compute.Stream, x, y, out view.Vector[T]) error {
	return o.DotConjAsync(c, s, x, y, out)
}

// COPY and SWAP retain the ordinary Go-native Copy and Swap contracts.
func (o Operations[T]) COPY(c context.Context, e *compute.Execution, dst, src view.Vector[T]) error {
	return o.Copy(c, e, dst, src)
}
func (o Operations[T]) COPYAsync(c context.Context, s *compute.Stream, dst, src view.Vector[T]) error {
	return o.CopyAsync(c, s, dst, src)
}
func (o Operations[T]) SWAP(c context.Context, e *compute.Execution, y, x view.Vector[T]) error {
	return o.Swap(c, e, y, x)
}
func (o Operations[T]) SWAPAsync(c context.Context, s *compute.Stream, y, x view.Vector[T]) error {
	return o.SwapAsync(c, s, y, x)
}

// DOT is the unconjugated product, including the real BLAS dot product.
func (o Operations[T]) DOT(c context.Context, e *compute.Execution, x, y view.Vector[T]) (T, error) {
	return o.Dot(c, e, x, y)
}
func (o Operations[T]) DOTAsync(c context.Context, s *compute.Stream, x, y, out view.Vector[T]) error {
	return o.DotAsync(c, s, x, y, out)
}
