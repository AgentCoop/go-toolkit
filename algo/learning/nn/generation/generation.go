// Package generation implements seeded token sampling and cached generation.
package generation

import (
	"context"
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/model"
	"math"
	"math/rand"
	"sort"
)

type Sampling struct {
	// Zero temperature selects greedy decoding. Positive temperature samples.
	Temperature float64
	// Zero TopK or TopP disables that filter.
	TopK int
	TopP float64
}
type candidate struct {
	id            int
	score, weight float64
}

func (o Sampling) validate(n int) error {
	if n < 1 || o.Temperature < 0 || math.IsNaN(o.Temperature) || math.IsInf(o.Temperature, 0) || o.TopK < 0 || o.TopK > n || o.TopP < 0 || o.TopP > 1 || math.IsNaN(o.TopP) {
		return learning.ErrInvalidOption
	}
	return nil
}

// Sample applies top-k followed by nucleus filtering. Ties prefer lower IDs.
func Sample(logits []float64, o Sampling, rng *rand.Rand) (int, error) {
	if e := o.validate(len(logits)); e != nil {
		return 0, e
	}
	choices := make([]candidate, len(logits))
	for i, x := range logits {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, learning.ErrNonFinite
		}
		choices[i] = candidate{id: i, score: x}
	}
	sort.SliceStable(choices, func(i, j int) bool { return choices[i].score > choices[j].score })
	if o.Temperature == 0 {
		return choices[0].id, nil
	}
	if rng == nil {
		return 0, learning.ErrInvalidOption
	}
	if o.TopK > 0 {
		choices = choices[:o.TopK]
	}
	max := choices[0].score
	sum := 0.
	for i := range choices {
		choices[i].weight = math.Exp((choices[i].score - max) / o.Temperature)
		sum += choices[i].weight
	}
	if o.TopP > 0 && o.TopP < 1 {
		cumulative := 0.
		for i, c := range choices {
			cumulative += c.weight
			if cumulative >= o.TopP*sum {
				choices = choices[:i+1]
				sum = cumulative
				break
			}
		}
	}
	u := rng.Float64() * sum
	for _, c := range choices {
		if u < c.weight {
			return c.id, nil
		}
		u -= c.weight
	}
	return choices[len(choices)-1].id, nil
}

type Options struct {
	Sampling     Sampling
	MaxNewTokens int
	StopAtEOS    bool
	EOS          int
	Seed         int64
}

// Generate returns the prompt followed by sampled tokens, stopping at EOS or
// the requested length. Requests exceeding the model context are rejected.
func Generate(ctx context.Context, m *model.Transformer, prompt []int, o Options) (tokens []int, err error) {
	if m == nil || m.Execution() == nil {
		return nil, learning.ErrInvalidOption
	}
	if ctx == nil {
		return nil, learning.ErrInvalidOption
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	cfg := m.Options()
	if !cfg.Causal || o.MaxNewTokens < 0 || len(prompt) > cfg.MaxTokens || o.MaxNewTokens > cfg.MaxTokens-len(prompt) || o.StopAtEOS && (o.EOS < 0 || o.EOS >= cfg.Vocabulary) {
		return nil, learning.ErrInvalidOption
	}
	if err = m.ValidateTokens(prompt, 1, len(prompt)); err != nil {
		return nil, err
	}
	if err = o.Sampling.validate(cfg.Vocabulary); err != nil {
		return nil, err
	}
	tokens = append([]int(nil), prompt...)
	if o.MaxNewTokens == 0 {
		return tokens, nil
	}
	c, err := m.NewKVCache(ctx)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, c.Close()) }()
	logits, err := m.Decode(ctx, c, prompt)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(o.Seed))
	for i := 0; i < o.MaxNewTokens; i++ {
		id, e := Sample(logits[len(logits)-cfg.Vocabulary:], o.Sampling, rng)
		if e != nil {
			return nil, e
		}
		tokens = append(tokens, id)
		if o.StopAtEOS && id == o.EOS || i+1 == o.MaxNewTokens {
			break
		}
		logits, e = m.Decode(ctx, c, []int{id})
		if e != nil {
			return nil, e
		}
	}
	return tokens, nil
}
