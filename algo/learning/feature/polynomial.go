// Package feature contains learned and deterministic feature transforms.
package feature

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"math"
	"math/big"
)

type PolynomialOptions struct {
	Degree                       int
	IncludeBias, InteractionOnly bool
}

// Polynomial generates monomials in increasing degree and lexicographic
// feature-index order. InteractionOnly excludes repeated feature indices.
type Polynomial struct {
	features int
	terms    [][]int
}

func FitPolynomial(x dense.Matrix[float64], o PolynomialOptions) (*Polynomial, error) {
	if err := check.Matrix(x); err != nil {
		return nil, err
	}
	if o.Degree < 1 {
		return nil, learning.ErrInvalidOption
	}
	p := x.Cols()
	d := o.Degree
	if o.InteractionOnly {
		d = min(d, p)
	}
	// Bound term count before enumeration (and before int addition).
	count := big.NewInt(0)
	metadata := big.NewInt(0)
	if o.IncludeBias {
		count.SetInt64(1)
	}
	if !o.InteractionOnly && d > math.MaxInt-p {
		return nil, learning.ErrDimension
	}
	// Even a single feature contributes one term per degree. Cap the
	// reference implementation's metadata to avoid unbounded expansion.
	if d > 10000 {
		return nil, learning.ErrDimension
	}
	for k := 1; k <= d; k++ {
		n := p
		if !o.InteractionOnly {
			n = p + k - 1
		}
		terms := new(big.Int).Binomial(int64(n), int64(k))
		count.Add(count, terms)
		metadata.Add(metadata, new(big.Int).Mul(terms, big.NewInt(int64(k))))
		if metadata.Cmp(big.NewInt(10000000)) > 0 {
			return nil, learning.ErrDimension
		}
		if count.Cmp(big.NewInt(int64(min(math.MaxInt/x.Rows(), 1000000)))) > 0 {
			return nil, learning.ErrDimension
		}
	}
	m := &Polynomial{features: p}
	if o.IncludeBias {
		m.terms = append(m.terms, []int{})
	}
	for k := 1; k <= d; k++ {
		idx := make([]int, k)
		if o.InteractionOnly {
			for i := range idx {
				idx[i] = i
			}
		}
		for {
			m.terms = append(m.terms, append([]int(nil), idx...))
			j := k - 1
			for j >= 0 {
				limit := p - 1
				if o.InteractionOnly {
					limit = p - k + j
				}
				if idx[j] < limit {
					break
				}
				j--
			}
			if j < 0 {
				break
			}
			idx[j]++
			for l := j + 1; l < k; l++ {
				idx[l] = idx[l-1]
				if o.InteractionOnly {
					idx[l]++
				}
			}
		}
	}
	return m, nil
}
func (m *Polynomial) OutputSize() int {
	if m == nil {
		return 0
	}
	return len(m.terms)
}
func (m *Polynomial) Transform(x dense.Matrix[float64]) (dense.Matrix[float64], error) {
	if m == nil || len(m.terms) == 0 {
		return dense.Matrix[float64]{}, learning.ErrNotFitted
	}
	if err := check.Prediction(x, m.features); err != nil {
		return dense.Matrix[float64]{}, err
	}
	out, err := dense.Zeros[float64](x.Rows(), len(m.terms))
	if err != nil {
		return out, learning.ErrDimension
	}
	for i := 0; i < x.Rows(); i++ {
		for j, t := range m.terms {
			v := 1.
			for _, k := range t {
				v *= x.At(i, k)
			}
			if !check.Finite(v) {
				return dense.Matrix[float64]{}, learning.ErrNonFinite
			}
			out.Set(i, j, v)
		}
	}
	return out, nil
}
