// Package adagrad exposes AdaGrad optimizer constructors.
package adagrad

import (
	"context"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
)

// Options configures AdaGrad. Zero values use stochastic.Config defaults.
// AdaGrad uses the accumulated squared gradients.
type Options struct{ LearningRate, Epsilon, WeightDecay float64 }

func (o Options) config() stochastic.Config {
	return stochastic.Config{Kind: stochastic.AdaGrad, LearningRate: o.LearningRate, Epsilon: o.Epsilon, WeightDecay: o.WeightDecay}
}
func New(n int, o Options) (*stochastic.Optimizer, error) { return stochastic.New(n, o.config()) }
func NewResident(ctx context.Context, e *compute.Execution, n int, o Options) (*stochastic.Resident, error) {
	return stochastic.NewResident(ctx, e, n, o.config())
}
