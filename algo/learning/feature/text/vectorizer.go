// Package text implements deterministic bag-of-words and TF-IDF features
// for text classification. Fit on training documents only; use the fitted
// vocabulary unchanged for validation, test and inference.
package text

import (
	"context"
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode"

	"go-toolkit/algo/learning"
	"go-toolkit/ds/matrix/dense"
)

var tokenPattern = regexp.MustCompile(`https?://[^\s]+|www\.[^\s]+|[\p{L}\p{M}\p{N}]+`)

// Tokenize lowercases Unicode text, splits on punctuation, normalizes URLs
// and standalone numeric tokens, and retains token order.
func Tokenize(document string) []string {
	matches := tokenPattern.FindAllString(strings.ToLower(document), -1)
	for i, word := range matches {
		if strings.HasPrefix(word, "http://") || strings.HasPrefix(word, "https://") || strings.HasPrefix(word, "www.") {
			matches[i] = "<url>"
			continue
		}
		numeric := true
		for _, r := range word {
			if !unicode.IsNumber(r) {
				numeric = false
				break
			}
		}
		if numeric {
			matches[i] = "<num>"
		}
	}
	return matches
}
func terms(document string, bigrams bool) []string {
	words := Tokenize(document)
	if !bigrams || len(words) < 2 {
		return words
	}
	n := len(words)
	for i := 1; i < n; i++ {
		words = append(words, words[i-1]+" "+words[i])
	}
	return words
}

// Options controls vocabulary selection. Zero MinDocumentFrequency means
// one; zero MaxFeatures means unlimited. Ties use lexical order.
type Options struct {
	MaxFeatures, MinDocumentFrequency int
	Bigrams                           bool
}

// Mode selects raw term counts or smoothed TF-IDF with L2 normalization.
type Mode uint8

const (
	Counts Mode = iota
	TFIDF
)

const Version = 1

// Snapshot is the complete, detached, versioned feature transformation.
// Column i always represents Terms[i] with the corresponding IDF weight.
type Snapshot struct {
	Version int       `json:"version"`
	Bigrams bool      `json:"bigrams"`
	Terms   []string  `json:"terms"`
	IDF     []float64 `json:"idf"`
}

// Vectorizer owns an immutable fitted vocabulary and IDF weights.
// Transform and Snapshot can safely be called concurrently.
type Vectorizer struct {
	state Snapshot
	index map[string]int
}

func (v *Vectorizer) Len() int {
	if v == nil {
		return 0
	}
	return len(v.state.Terms)
}
func (v *Vectorizer) Snapshot() Snapshot {
	if v == nil {
		return Snapshot{}
	}
	s := v.state
	s.Terms = slices.Clone(s.Terms)
	s.IDF = slices.Clone(s.IDF)
	return s
}

// Restore validates serialized feature state, preserving its column order.
func Restore(s Snapshot) (*Vectorizer, error) {
	if s.Version != Version || len(s.Terms) == 0 || len(s.Terms) != len(s.IDF) {
		return nil, learning.ErrInvalidOption
	}
	ix := make(map[string]int, len(s.Terms))
	for i, k := range s.Terms {
		if strings.TrimSpace(k) != k || k == "" || strings.Count(k, " ") > 1 || (!s.Bigrams && strings.Contains(k, " ")) {
			return nil, learning.ErrInvalidOption
		}
		if _, ok := ix[k]; ok {
			return nil, learning.ErrInvalidOption
		}
		w := s.IDF[i]
		if !(w >= 1) || math.IsInf(w, 0) {
			return nil, learning.ErrNonFinite
		}
		ix[k] = i
	}
	s.Terms = slices.Clone(s.Terms)
	s.IDF = slices.Clone(s.IDF)
	return &Vectorizer{state: s, index: ix}, nil
}

// Fit computes document frequencies from training text. Most frequent
// terms are chosen first, breaking ties lexically. Smoothed IDF is
// log((1+documents)/(1+documentFrequency))+1.
func Fit(ctx context.Context, documents []string, o Options) (*Vectorizer, error) {
	if ctx == nil {
		return nil, learning.ErrInvalidContext
	}
	if len(documents) == 0 {
		return nil, learning.ErrDimension
	}
	if o.MaxFeatures < 0 || o.MinDocumentFrequency < 0 {
		return nil, learning.ErrInvalidOption
	}
	minDF := max(1, o.MinDocumentFrequency)
	counts := make(map[string]int)
	for _, doc := range documents {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		seen := make(map[string]bool)
		for _, term := range terms(doc, o.Bigrams) {
			if !seen[term] {
				seen[term] = true
				counts[term]++
			}
		}
	}
	vocab := make([]string, 0, len(counts))
	for term, n := range counts {
		if n >= minDF {
			vocab = append(vocab, term)
		}
	}
	if len(vocab) == 0 {
		return nil, learning.ErrDimension
	}
	sort.Slice(vocab, func(i, j int) bool {
		a, b := counts[vocab[i]], counts[vocab[j]]
		if a == b {
			return vocab[i] < vocab[j]
		}
		return a > b
	})
	if o.MaxFeatures > 0 && len(vocab) > o.MaxFeatures {
		vocab = vocab[:o.MaxFeatures]
	}
	idf := make([]float64, len(vocab))
	for i, word := range vocab {
		idf[i] = math.Log((1+float64(len(documents)))/(1+float64(counts[word]))) + 1
	}
	return Restore(Snapshot{Version: Version, Bigrams: o.Bigrams, Terms: vocab, IDF: idf})
}

// Transform returns a dense row-major feature matrix. Unknown terms contribute
// nothing. A document without recognized terms produces an all-zero row.
func (v *Vectorizer) Transform(ctx context.Context, documents []string, mode Mode) (dense.Matrix[float64], error) {
	var zero dense.Matrix[float64]
	if ctx == nil {
		return zero, learning.ErrInvalidContext
	}
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	if v.Len() == 0 {
		return zero, learning.ErrNotFitted
	}
	if mode != Counts && mode != TFIDF {
		return zero, learning.ErrInvalidOption
	}
	if len(documents) == 0 || len(documents) > math.MaxInt/8/v.Len() {
		return zero, learning.ErrDimension
	}
	out, err := dense.Zeros[float64](len(documents), v.Len())
	if err != nil {
		return zero, err
	}
	for i, doc := range documents {
		if err = ctx.Err(); err != nil {
			return zero, err
		}
		row := out.Row(i)
		for _, term := range terms(doc, v.state.Bigrams) {
			if j, ok := v.index[term]; ok {
				row[j]++
			}
		}
		if mode == TFIDF {
			var norm float64
			for j := range row {
				row[j] *= v.state.IDF[j]
				norm = math.Hypot(norm, row[j])
			}
			if norm > 0 {
				for j := range row {
					row[j] /= norm
				}
			}
		}
	}
	return out, nil
}
