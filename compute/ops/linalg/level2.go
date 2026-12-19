package linalg

import (
	"context"
	"errors"
	"go-toolkit/compute"
	"go-toolkit/compute/dispatch"
	"go-toolkit/compute/ops/vector"
	"go-toolkit/compute/view"
	"math"
)

// Level2Storage defines the physical layout of a structured matrix.
// Band storage uses BLAS column-band indexing, wherever the underlying
// strided view is stored. Packed storage is a column-wise triangular vector.
type Level2Storage uint8

const (
	FullStorage Level2Storage = iota
	BandStorage
	PackedStorage
)

type Level2Kind uint8

const (
	General Level2Kind = iota
	Symmetric
	Hermitian
	Triangular
)

// Level2Params is the normalized mathematical contract for a backend kernel.
// Rows and Cols describe the logical matrix, not its compact storage.
type Level2Params struct {
	Storage                Level2Storage
	Kind                   Level2Kind
	Triangle               Triangle
	Trans                  Transpose
	Diagonal               Diagonal
	Rows, Cols             int
	KL, KU                 int
	Rank2, ConjRank, Solve bool
}

// Level2Kernel uses physical storage a, input x and output y for multiplication;
// triangular operations use x=y, rank updates mutate a and read x,y.
type Level2Kernel[T vector.Number] func(context.Context, compute.KernelContext, view.Matrix[T], view.Vector[T], view.Vector[T], T, T, Level2Params) error

// Level2Operations contains the three typed structured BLAS dispatch families.
type Level2Operations[T vector.Number] struct {
	MatVecOp, MatVecAsyncOp         dispatch.Operation[Level2Kernel[T]]
	TriVecOp, TriVecAsyncOp         dispatch.Operation[Level2Kernel[T]]
	RankUpdateOp, RankUpdateAsyncOp dispatch.Operation[Level2Kernel[T]]
}

func defineLevel2[T vector.Number](suffix string) Level2Operations[T] {
	op := func(n string) dispatch.Operation[Level2Kernel[T]] {
		return dispatch.Define[Level2Kernel[T]]("linalg." + n + "." + suffix)
	}
	return Level2Operations[T]{op("matvec_ex"), op("matvec_ex.async"), op("trivec"), op("trivec.async"), op("rank_update"), op("rank_update.async")}
}

var ErrBandwidth = errors.New("compute/linalg: invalid matrix bandwidth")

// packedLength computes n*(n+1)/2 without intermediate overflow.
func packedLength(n int) (int, error) {
	if n < 0 || n == math.MaxInt {
		return 0, vector.ErrLengthMismatch
	}
	a, b := n, n+1
	if a%2 == 0 {
		a /= 2
	} else {
		b /= 2
	}
	if a != 0 && b > math.MaxInt/a {
		return 0, vector.ErrLengthMismatch
	}
	return a * b, nil
}

func (p Level2Params) validateStorage(rows, cols int) error {
	if !validTriangle(p.Triangle) {
		return ErrTriangle
	}
	if p.Trans != NoTrans && p.Trans != Trans && p.Trans != ConjTrans {
		return ErrTranspose
	}
	if p.Diagonal != NonUnit && p.Diagonal != Unit {
		return ErrDiagonal
	}
	if p.Rows < 0 || p.Cols < 0 || (p.Kind != General && p.Rows != p.Cols) {
		return vector.ErrLengthMismatch
	}
	switch p.Storage {
	case FullStorage:
		if rows != p.Rows || cols != p.Cols {
			return vector.ErrLengthMismatch
		}
	case BandStorage:
		if p.KL < 0 || p.KU < 0 || p.KL > math.MaxInt-1-p.KU {
			return ErrBandwidth
		}
		if rows < p.KL+p.KU+1 {
			return ErrBandwidth
		}
		if cols != p.Cols {
			return vector.ErrLengthMismatch
		}
	case PackedStorage:
		size, err := packedLength(p.Rows)
		if err != nil {
			return err
		}
		if rows != size || cols != 1 {
			return vector.ErrLengthMismatch
		}
	default:
		return vector.ErrLengthMismatch
	}
	return nil
}

// StoredIndex maps logical matrix coordinates to physical storage coordinates.
// ok is false for unstored entries; callers must reflect symmetric/Hermitian
// entries and apply transpose before invoking this method.
func (p Level2Params) StoredIndex(i, j int) (r, c int, ok bool) {
	if p.Kind != General && ((p.Triangle == Upper && i > j) || (p.Triangle == Lower && i < j)) {
		return 0, 0, false
	}
	switch p.Storage {
	case FullStorage:
		return i, j, true
	case BandStorage:
		if i-j > p.KL || j-i > p.KU {
			return 0, 0, false
		}
		return p.KU + i - j, j, true
	case PackedStorage:
		// Validated packed size bounds both products. Divide before multiplying.
		if p.Triangle == Upper {
			start, _ := packedLength(j)
			return start + i, 0, true
		}
		size, _ := packedLength(p.Rows)
		tail, _ := packedLength(p.Rows - j)
		return size - tail + i - j, 0, true
	}
	return 0, 0, false
}

type level2Mode uint8

const (
	level2MatVec level2Mode = iota
	level2TriVec
	level2RankUpdate
)

func (o Level2Operations[T]) call(ctx context.Context, e *compute.Execution, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha, beta T, p Level2Params, mode level2Mode) error {
	if err := validate(ctx, e, a, x, y); err != nil {
		return err
	}
	if err := p.validateStorage(a.Rows(), a.Cols()); err != nil {
		return err
	}
	var op dispatch.Operation[Level2Kernel[T]]
	switch mode {
	case level2MatVec:
		rows, cols := p.Rows, p.Cols
		if p.Trans != NoTrans {
			rows, cols = cols, rows
		}
		if y.Len() != rows || x.Len() != cols {
			return vector.ErrLengthMismatch
		}
		if y.MaySelfOverlap() {
			return vector.ErrOverlappingOutput
		}
		if y.Alias(x) != view.Disjoint || y.Dense().Alias(a.Dense()) != view.Disjoint {
			return vector.ErrAliasing
		}
		op = o.MatVecOp
		if s != nil {
			op = o.MatVecAsyncOp
		}
	case level2TriVec:
		if x.Len() != p.Rows {
			return vector.ErrLengthMismatch
		}
		if x.MaySelfOverlap() {
			return vector.ErrOverlappingOutput
		}
		if x.Dense().Alias(a.Dense()) != view.Disjoint {
			return vector.ErrAliasing
		}
		op = o.TriVecOp
		if s != nil {
			op = o.TriVecAsyncOp
		}
	case level2RankUpdate:
		if x.Len() != p.Rows || y.Len() != p.Cols {
			return vector.ErrLengthMismatch
		}
		if a.MaySelfOverlap() {
			return vector.ErrOverlappingOutput
		}
		if a.Dense().Alias(x.Dense()) != view.Disjoint || a.Dense().Alias(y.Dense()) != view.Disjoint {
			return vector.ErrAliasing
		}
		op = o.RankUpdateOp
		if s != nil {
			op = o.RankUpdateAsyncOp
		}
	}
	f, err := resolve(e, op, a, x, y)
	if err != nil {
		return err
	}
	run := func(c context.Context, k compute.KernelContext) error { return f(c, k, a, x, y, alpha, beta, p) }
	if s != nil {
		return s.Submit(ctx, run)
	}
	return e.Run(ctx, run)
}

func fullParams[T vector.Number](a view.Matrix[T], kind Level2Kind, t Triangle, trans Transpose, d Diagonal) Level2Params {
	return Level2Params{Rows: a.Rows(), Cols: a.Cols(), Kind: kind, Triangle: t, Trans: trans, Diagonal: d}
}
func bandParams(n, k int, kind Level2Kind, t Triangle, trans Transpose, d Diagonal) Level2Params {
	p := Level2Params{Storage: BandStorage, Rows: n, Cols: n, Kind: kind, Triangle: t, Trans: trans, Diagonal: d}
	if t == Upper {
		p.KU = k
	} else {
		p.KL = k
	}
	return p
}
func packedParams(n int, kind Level2Kind, t Triangle, trans Transpose, d Diagonal) Level2Params {
	return Level2Params{Storage: PackedStorage, Rows: n, Cols: n, Kind: kind, Triangle: t, Trans: trans, Diagonal: d}
}

// GEMVEx multiplies by op(A), including conjugate transpose.
func (o Level2Operations[T]) GEMVEx(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, trans Transpose) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, fullParams(a, General, Lower, trans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) GEMVExAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, trans Transpose) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, fullParams(a, General, Lower, trans, NonUnit), level2MatVec)
}

// GBMV multiplies a rectangular BLAS band matrix.
func (o Level2Operations[T]) GBMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], rows, kl, ku int, alpha, beta T, trans Transpose) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, Level2Params{Storage: BandStorage, Kind: General, Rows: rows, Cols: a.Cols(), KL: kl, KU: ku, Trans: trans}, level2MatVec)
}

func (o Level2Operations[T]) GBMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], rows, kl, ku int, alpha, beta T, trans Transpose) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, Level2Params{Storage: BandStorage, Kind: General, Rows: rows, Cols: a.Cols(), KL: kl, KU: ku, Trans: trans}, level2MatVec)
}

// SYMV multiplies using one stored triangle.
func (o Level2Operations[T]) SYMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, t Triangle) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, fullParams(a, Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) SYMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, t Triangle) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, fullParams(a, Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

// HEMV multiplies using one stored triangle.
func (o Level2Operations[T]) HEMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, t Triangle) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, fullParams(a, Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) HEMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], alpha, beta T, t Triangle) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, fullParams(a, Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

// SBMV multiplies a structured band matrix.
func (o Level2Operations[T]) SBMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], k int, alpha, beta T, t Triangle) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, bandParams(a.Cols(), k, Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) SBMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], k int, alpha, beta T, t Triangle) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, bandParams(a.Cols(), k, Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

// HBMV multiplies a structured band matrix.
func (o Level2Operations[T]) HBMV(ctx context.Context, e *compute.Execution, y view.Vector[T], a view.Matrix[T], x view.Vector[T], k int, alpha, beta T, t Triangle) error {

	return o.call(ctx, e, nil, a, x, y, alpha, beta, bandParams(a.Cols(), k, Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) HBMVAsync(ctx context.Context, s *compute.Stream, y view.Vector[T], a view.Matrix[T], x view.Vector[T], k int, alpha, beta T, t Triangle) error {

	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, bandParams(a.Cols(), k, Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

// SPMV multiplies a packed triangle.
func (o Level2Operations[T]) SPMV(ctx context.Context, e *compute.Execution, y, ap, x view.Vector[T], alpha, beta T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	return o.call(ctx, e, nil, a, x, y, alpha, beta, packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) SPMVAsync(ctx context.Context, s *compute.Stream, y, ap, x view.Vector[T], alpha, beta T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit), level2MatVec)
}

// HPMV multiplies a packed triangle.
func (o Level2Operations[T]) HPMV(ctx context.Context, e *compute.Execution, y, ap, x view.Vector[T], alpha, beta T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	return o.call(ctx, e, nil, a, x, y, alpha, beta, packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

func (o Level2Operations[T]) HPMVAsync(ctx context.Context, s *compute.Stream, y, ap, x view.Vector[T], alpha, beta T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, beta, packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit), level2MatVec)
}

// TRMV multiplies the vector in place.
func (o Level2Operations[T]) TRMV(ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], t Triangle, trans Transpose, d Diagonal) error {

	p := fullParams(a, Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TRMVAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a view.Matrix[T], t Triangle, trans Transpose, d Diagonal) error {

	p := fullParams(a, Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// TRSVEx solves the triangular system in place.
func (o Level2Operations[T]) TRSVEx(ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], t Triangle, trans Transpose, d Diagonal) error {

	p := fullParams(a, Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TRSVExAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a view.Matrix[T], t Triangle, trans Transpose, d Diagonal) error {

	p := fullParams(a, Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// TBMV multiplies the vector in place.
func (o Level2Operations[T]) TBMV(ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], k int, t Triangle, trans Transpose, d Diagonal) error {

	p := bandParams(a.Cols(), k, Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TBMVAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a view.Matrix[T], k int, t Triangle, trans Transpose, d Diagonal) error {

	p := bandParams(a.Cols(), k, Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// TBSV solves the triangular system in place.
func (o Level2Operations[T]) TBSV(ctx context.Context, e *compute.Execution, x view.Vector[T], a view.Matrix[T], k int, t Triangle, trans Transpose, d Diagonal) error {

	p := bandParams(a.Cols(), k, Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TBSVAsync(ctx context.Context, s *compute.Stream, x view.Vector[T], a view.Matrix[T], k int, t Triangle, trans Transpose, d Diagonal) error {

	p := bandParams(a.Cols(), k, Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// TPMV multiplies the vector in place.
func (o Level2Operations[T]) TPMV(ctx context.Context, e *compute.Execution, x, ap view.Vector[T], t Triangle, trans Transpose, d Diagonal) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TPMVAsync(ctx context.Context, s *compute.Stream, x, ap view.Vector[T], t Triangle, trans Transpose, d Diagonal) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Triangular, t, trans, d)
	p.Solve = false
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// TPSV solves the triangular system in place.
func (o Level2Operations[T]) TPSV(ctx context.Context, e *compute.Execution, x, ap view.Vector[T], t Triangle, trans Transpose, d Diagonal) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, e, nil, a, x, x, T(1), T(0), p, level2TriVec)
}

func (o Level2Operations[T]) TPSVAsync(ctx context.Context, s *compute.Stream, x, ap view.Vector[T], t Triangle, trans Transpose, d Diagonal) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Triangular, t, trans, d)
	p.Solve = true
	return o.call(ctx, s.Execution(), s, a, x, x, T(1), T(0), p, level2TriVec)
}

// GERC updates the matrix.
func (o Level2Operations[T]) GERC(ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T], alpha T) error {

	p := fullParams(a, General, Lower, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = true
	return o.call(ctx, e, nil, a, x, y, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) GERCAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha T) error {

	p := fullParams(a, General, Lower, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = true
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, T(0), p, level2RankUpdate)
}

// SYR updates the selected stored triangle.
func (o Level2Operations[T]) SYR(ctx context.Context, e *compute.Execution, a view.Matrix[T], x view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, x, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) SYRAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], x view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, x, alpha, T(0), p, level2RankUpdate)
}

// HER updates the selected stored triangle.
func (o Level2Operations[T]) HER(ctx context.Context, e *compute.Execution, a view.Matrix[T], x view.Vector[T], alpha float64, t Triangle) error {

	p := fullParams(a, Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, x, realCoefficient[T](alpha), T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) HERAsync(ctx context.Context, s *compute.Stream, a view.Matrix[T], x view.Vector[T], alpha float64, t Triangle) error {

	p := fullParams(a, Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, x, realCoefficient[T](alpha), T(0), p, level2RankUpdate)
}

// SYR2 updates the selected stored triangle.
func (o Level2Operations[T]) SYR2(ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, y, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) SYR2Async(ctx context.Context, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, T(0), p, level2RankUpdate)
}

// HER2 updates the selected stored triangle.
func (o Level2Operations[T]) HER2(ctx context.Context, e *compute.Execution, a view.Matrix[T], x, y view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, y, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) HER2Async(ctx context.Context, s *compute.Stream, a view.Matrix[T], x, y view.Vector[T], alpha T, t Triangle) error {

	p := fullParams(a, Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, T(0), p, level2RankUpdate)
}

// SPR updates the selected stored triangle.
func (o Level2Operations[T]) SPR(ctx context.Context, e *compute.Execution, ap view.Vector[T], x view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, x, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) SPRAsync(ctx context.Context, s *compute.Stream, ap view.Vector[T], x view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, x, alpha, T(0), p, level2RankUpdate)
}

// HPR updates the selected stored triangle.
func (o Level2Operations[T]) HPR(ctx context.Context, e *compute.Execution, ap view.Vector[T], x view.Vector[T], alpha float64, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, x, realCoefficient[T](alpha), T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) HPRAsync(ctx context.Context, s *compute.Stream, ap view.Vector[T], x view.Vector[T], alpha float64, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = false
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, x, realCoefficient[T](alpha), T(0), p, level2RankUpdate)
}

// SPR2 updates the selected stored triangle.
func (o Level2Operations[T]) SPR2(ctx context.Context, e *compute.Execution, ap view.Vector[T], x, y view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, y, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) SPR2Async(ctx context.Context, s *compute.Stream, ap view.Vector[T], x, y view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Symmetric, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, T(0), p, level2RankUpdate)
}

// HPR2 updates the selected stored triangle.
func (o Level2Operations[T]) HPR2(ctx context.Context, e *compute.Execution, ap view.Vector[T], x, y view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, e, nil, a, x, y, alpha, T(0), p, level2RankUpdate)
}

func (o Level2Operations[T]) HPR2Async(ctx context.Context, s *compute.Stream, ap view.Vector[T], x, y view.Vector[T], alpha T, t Triangle) error {
	a, err := ap.AsColumnMatrix()
	if err != nil {
		return err
	}
	p := packedParams(x.Len(), Hermitian, t, NoTrans, NonUnit)
	p.Rank2 = true
	p.ConjRank = false
	return o.call(ctx, s.Execution(), s, a, x, y, alpha, T(0), p, level2RankUpdate)
}
