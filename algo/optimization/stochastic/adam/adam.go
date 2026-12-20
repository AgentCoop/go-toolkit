// Package adam exposes Adam optimizer constructors.
package adam

import (
	"context"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Options configures Adam. Zero values use stochastic.Config defaults.
// Adam uses bias-corrected first and second moments. Positive WeightDecay selects AdamW.
type Options struct{ LearningRate, Beta1, Beta2, Epsilon, WeightDecay float64 }

func (o Options) config() stochastic.Config {
	return stochastic.Config{Kind: stochastic.Adam, LearningRate: o.LearningRate, Beta1: o.Beta1, Beta2: o.Beta2, Epsilon: o.Epsilon, WeightDecay: o.WeightDecay}
}
func New(n int, o Options) (*stochastic.Optimizer, error) { return stochastic.New(n, o.config()) }
func NewResident(ctx context.Context, e *compute.Execution, n int, o Options) (*stochastic.Resident, error) {
	return stochastic.NewResident(ctx, e, n, o.config())
}
