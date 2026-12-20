// Package momentum exposes Momentum optimizer constructors.
package momentum

import (
	"context"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Options configures Momentum. Zero values use stochastic.Config defaults.
// Classical momentum or Nesterov-style updates.
type Options struct {
	LearningRate, Beta, WeightDecay float64
	Nesterov                        bool
}

func (o Options) config() stochastic.Config {
	return stochastic.Config{Kind: stochastic.Momentum, LearningRate: o.LearningRate, Beta1: o.Beta, WeightDecay: o.WeightDecay, Nesterov: o.Nesterov}
}
func New(n int, o Options) (*stochastic.Optimizer, error) { return stochastic.New(n, o.config()) }
func NewResident(ctx context.Context, e *compute.Execution, n int, o Options) (*stochastic.Resident, error) {
	return stochastic.NewResident(ctx, e, n, o.config())
}
