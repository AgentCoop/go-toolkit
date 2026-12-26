package text

import (
	"context"
	"math"
	"slices"

	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/sparse/csr"
)

// TransformSparse returns canonical CSR with the same columns and numerical
// values as Transform, without allocating a documents-by-vocabulary matrix.
func (v *Vectorizer) TransformSparse(ctx context.Context, documents []string, mode Mode) (*csr.Matrix[float64], error) {
	if err := check.Context(ctx); err != nil {
		return nil, err
	}
	if v.Len() == 0 {
		return nil, learning.ErrNotFitted
	}
	if mode != Counts && mode != TFIDF {
		return nil, learning.ErrInvalidOption
	}
	if len(documents) == 0 || len(documents) == math.MaxInt {
		return nil, learning.ErrDimension
	}
	offsets := make([]int, len(documents)+1)
	var indices []int
	var values []float64
	counts := make(map[int]float64)
	keys := make([]int, 0)
	for i, doc := range documents {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		clear(counts)
		keys = keys[:0]
		for _, term := range terms(doc, v.state.Bigrams) {
			if j, ok := v.index[term]; ok {
				if counts[j] == 0 {
					keys = append(keys, j)
				}
				counts[j]++
			}
		}
		slices.Sort(keys)
		begin := len(values)
		norm := 0.
		for _, j := range keys {
			a := counts[j]
			if mode == TFIDF {
				a *= v.state.IDF[j]
				norm = math.Hypot(norm, a)
			}
			indices = append(indices, j)
			values = append(values, a)
		}
		if mode == TFIDF && norm > 0 {
			for k := begin; k < len(values); k++ {
				values[k] /= norm
			}
		}
		offsets[i+1] = len(values)
	}
	return csr.New(len(documents), v.Len(), offsets, indices, values)
}
