package approximation

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/numeric/internal/num"
)

// PolynomialModel uses Chebyshev coefficients on t=(x-Center)/Scale.
// Evaluation uses Clenshaw recurrence; no ill-conditioned conversion to
// unscaled powers of x is needed.
type PolynomialModel struct {
	Center, Scale                      float64
	coeff                              []float64
	Rank                               int
	ResidualNorm, WeightedResidualNorm float64
}

func (p PolynomialModel) Coefficients() []float64 { return slices.Clone(p.coeff) }
func (p PolynomialModel) Eval(x float64) float64 {
	if len(p.coeff) == 0 {
		return math.NaN()
	}
	t := (x - p.Center) / p.Scale
	a, b := 0.0, 0.0
	for i := len(p.coeff) - 1; i >= 1; i-- {
		a, b = p.coeff[i]+2*t*a-b, a
	}
	return p.coeff[0] + t*a - b
}

// FitPolynomial fits a degree-d polynomial in a scaled Chebyshev basis.
// Repeated abscissae are allowed; Rank reports identifiability.
func FitPolynomial(ctx context.Context, x, y []float64, degree int, o Options) (PolynomialModel, error) {
	var p PolynomialModel
	m := len(x)
	if ctx == nil || m == 0 || len(y) != m || degree < 0 || degree == math.MaxInt || m > math.MaxInt/(degree+1) {
		return p, ErrInvalidOptions
	}
	if err := ctx.Err(); err != nil {
		return p, err
	}
	if !num.AllFinite(x) || !num.AllFinite(y) {
		return p, ErrNonFinite
	}
	lo, hi := x[0], x[0]
	for _, v := range x {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	if d := hi - lo; num.FiniteReal(d) {
		p.Center = lo + d/2
		p.Scale = d / 2
	} else {
		p.Center = lo/2 + hi/2
		p.Scale = hi/2 - lo/2
	}
	if p.Scale == 0 {
		p.Scale = 1
	}
	n := degree + 1
	a := make([]float64, m*n)
	for i, v := range x {
		if err := ctx.Err(); err != nil {
			return PolynomialModel{}, err
		}
		row := a[i*n : (i+1)*n]
		t := (v - p.Center) / p.Scale
		row[0] = 1
		if n > 1 {
			row[1] = t
		}
		for k := 2; k < n; k++ {
			row[k] = 2*t*row[k-1] - row[k-2]
		}
	}
	ls, err := LeastSquares(ctx, m, n, a, y, o)
	p.coeff, p.Rank, p.ResidualNorm, p.WeightedResidualNorm = ls.Coefficients, ls.Rank, ls.ResidualNorm, ls.WeightedResidualNorm
	return p, err
}
