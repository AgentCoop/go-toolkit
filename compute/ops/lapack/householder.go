package lapack

import (
	"context"

	"go-toolkit/compute"
	"go-toolkit/compute/ops/linalg"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
)

// The packed factor stores R (QR) or L (LQ) and Householder vectors in A;
// tau is a resident vector of length min(m,n). LQ stores the reflector
// coefficients of QR(A^H), so it can share the same internal implementation.
func (o Operations[T]) qr(ctx context.Context, e *compute.Execution, s *compute.Stream, p OperationPair[QRKernel[T]], a, b view.Matrix[T], tau view.Vector[T], opts QOptions, mode int, lq bool) error {
	if tau.Len() != min(a.Rows(), a.Cols()) {
		return vector.ErrLengthMismatch
	}
	if !validTrans(opts.Trans) {
		return linalg.ErrTranspose
	}
	if opts.Side != linalg.Left && opts.Side != linalg.Right {
		return linalg.ErrSide
	}
	args := []operand{a, tau}
	dim := a.Rows()
	if lq {
		dim = a.Cols()
	}
	switch mode {
	case 1:
		if !lq && (b.Rows() != dim || b.Cols() > dim) || lq && (b.Cols() != dim || b.Rows() > dim) {
			return vector.ErrLengthMismatch
		}
	case 2:
		if opts.Side == linalg.Left && b.Rows() != dim || opts.Side == linalg.Right && b.Cols() != dim {
			return vector.ErrLengthMismatch
		}
	case 3:
		if b.Rows() != max(a.Rows(), a.Cols()) {
			return vector.ErrLengthMismatch
		}
	}
	if mode != 0 {
		args = []operand{a, b, tau}
	}
	return run(ctx, e, s, p, func(c context.Context, k compute.KernelContext, f QRKernel[T]) error { return f(c, k, a, b, tau, opts) }, args...)
}

// GEQRF computes a compact Householder QR factorization.
func (o Operations[T]) GEQRF(ctx context.Context, e *compute.Execution, a view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, e, nil, o.GEQRFOp, a, a, tau, QOptions{}, 0, false)
}

// GEQRFAsync submits GEQRF to the stream.
func (o Operations[T]) GEQRFAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, s.Execution(), s, o.GEQRFOp, a, a, tau, QOptions{}, 0, false)
}

// GELQF computes a compact Householder LQ factorization.
func (o Operations[T]) GELQF(ctx context.Context, e *compute.Execution, a view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, e, nil, o.GELQFOp, a, a, tau, QOptions{}, 0, true)
}

// GELQFAsync submits GELQF to the stream.
func (o Operations[T]) GELQFAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, s.Execution(), s, o.GELQFOp, a, a, tau, QOptions{}, 0, true)
}

// ORGQR forms full or thin Q from the QR factor (also UNGQR for complex types).
func (o Operations[T]) ORGQR(ctx context.Context, e *compute.Execution, a, q view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, e, nil, o.ORGQROp, a, q, tau, QOptions{}, 1, false)
}

// ORGQRAsync submits ORGQR to the stream.
func (o Operations[T]) ORGQRAsync(ctx context.Context, s *compute.Stream, a, q view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, s.Execution(), s, o.ORGQROp, a, q, tau, QOptions{}, 1, false)
}

// ORGLQ forms full or thin Q from the LQ factor (also UNGLQ for complex types).
func (o Operations[T]) ORGLQ(ctx context.Context, e *compute.Execution, a, q view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, e, nil, o.ORGLQOp, a, q, tau, QOptions{}, 1, true)
}

// ORGLQAsync submits ORGLQ to the stream.
func (o Operations[T]) ORGLQAsync(ctx context.Context, s *compute.Stream, a, q view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, s.Execution(), s, o.ORGLQOp, a, q, tau, QOptions{}, 1, true)
}

// ORMQR applies op(Q) on either side of B (also UNMQR for complex types).
func (o Operations[T]) ORMQR(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.qr(ctx, e, nil, o.ORMQROp, a, b, tau, opts, 2, false)
}

// ORMQRAsync submits ORMQR to the stream.
func (o Operations[T]) ORMQRAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.qr(ctx, s.Execution(), s, o.ORMQROp, a, b, tau, opts, 2, false)
}

// ORMLQ applies op(Q) from LQ on either side of B (also UNMLQ for complex types).
func (o Operations[T]) ORMLQ(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.qr(ctx, e, nil, o.ORMLQOp, a, b, tau, opts, 2, true)
}

// ORMLQAsync submits ORMLQ to the stream.
func (o Operations[T]) ORMLQAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.qr(ctx, s.Execution(), s, o.ORMLQOp, a, b, tau, opts, 2, true)
}

// GELS solves a full-rank least-squares or minimum-norm problem. B has max(m,n) rows; the first n rows receive X.
func (o Operations[T]) GELS(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, e, nil, o.GELSOp, a, b, tau, QOptions{}, 3, false)
}

// GELSAsync submits GELS to the stream.
func (o Operations[T]) GELSAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.qr(ctx, s.Execution(), s, o.GELSOp, a, b, tau, QOptions{}, 3, false)
}

// UNGQR is the complex LAPACK spelling of ORGQR.
func (o Operations[T]) UNGQR(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.ORGQR(ctx, e, a, b, tau)
}

// UNGQRAsync is the complex LAPACK spelling of ORGQRAsync.
func (o Operations[T]) UNGQRAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.ORGQRAsync(ctx, s, a, b, tau)
}

// UNGLQ is the complex LAPACK spelling of ORGLQ.
func (o Operations[T]) UNGLQ(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.ORGLQ(ctx, e, a, b, tau)
}

// UNGLQAsync is the complex LAPACK spelling of ORGLQAsync.
func (o Operations[T]) UNGLQAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T]) error {
	return o.ORGLQAsync(ctx, s, a, b, tau)
}

// UNMQR is the complex LAPACK spelling of ORMQR.
func (o Operations[T]) UNMQR(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.ORMQR(ctx, e, a, b, tau, opts)
}

// UNMQRAsync is the complex LAPACK spelling of ORMQRAsync.
func (o Operations[T]) UNMQRAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.ORMQRAsync(ctx, s, a, b, tau, opts)
}

// UNMLQ is the complex LAPACK spelling of ORMLQ.
func (o Operations[T]) UNMLQ(ctx context.Context, e *compute.Execution, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.ORMLQ(ctx, e, a, b, tau, opts)
}

// UNMLQAsync is the complex LAPACK spelling of ORMLQAsync.
func (o Operations[T]) UNMLQAsync(ctx context.Context, s *compute.Stream, a, b view.Matrix[T], tau view.Vector[T], opts QOptions) error {
	return o.ORMLQAsync(ctx, s, a, b, tau, opts)
}
