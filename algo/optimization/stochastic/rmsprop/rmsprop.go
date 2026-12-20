// Package rmsprop exposes RMSProp optimizer constructors.
package rmsprop

import (
	"context"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Options configures RMSProp. Zero values use stochastic.Config defaults.
// RMSProp uses an exponentially weighted squared-gradient accumulator.
type Options struct{ LearningRate, Decay, Epsilon, WeightDecay float64 }

func (o Options) config() stochastic.Config {
	return stochastic.Config{Kind: stochastic.RMSProp, LearningRate: o.LearningRate, Beta2: o.Decay, Epsilon: o.Epsilon, WeightDecay: o.WeightDecay}
}
func New(n int, o Options) (*stochastic.Optimizer, error) { return stochastic.New(n, o.config()) }
func NewResident(ctx context.Context, e *compute.Execution, n int, o Options) (*stochastic.Resident, error) {
	return stochastic.NewResident(ctx, e, n, o.config())
}
