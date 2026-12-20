// Package sgd exposes SGD optimizer constructors.
package sgd

import (
	"context"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Options configures SGD. Zero values use stochastic.Config defaults.
// Stochastic/mini-batch gradient descent; decoupled weight decay is optional.
type Options struct{ LearningRate, WeightDecay float64 }

func (o Options) config() stochastic.Config {
	return stochastic.Config{Kind: stochastic.SGD, LearningRate: o.LearningRate, WeightDecay: o.WeightDecay}
}
func New(n int, o Options) (*stochastic.Optimizer, error) { return stochastic.New(n, o.config()) }
func NewResident(ctx context.Context, e *compute.Execution, n int, o Options) (*stochastic.Resident, error) {
	return stochastic.NewResident(ctx, e, n, o.config())
}
