# Optimization

General-purpose objective minimization and search algorithms independent of
neural network model types.

| Package | Responsibility | Status |
| --- | --- | --- |
| `linear` | Linear programming | Planned |
| `integer` | Integer and mixed-integer optimization | Planned |
| `constraint` | Constraint propagation and constrained search | Planned |
| `heuristic` | Metaheuristic and population-based search | Planned |
| `nonlinear/gradient` | Full-gradient descent with convergence/line search, conjugate gradient | Planned |
| `nonlinear/quasinewton` | BFGS and L-BFGS | Planned |
| `nonlinear/derivativefree` | Derivative-free objective minimization | Planned |
| `stochastic/sgd` | Gradient descent update | Implemented |
| `stochastic/momentum` | Momentum, Nesterov-style updates | Implemented |
| `stochastic/adagrad` | Adaptive cumulative squared gradient | Implemented |
| `stochastic/rmsprop` | Running-square adaptive updates | Implemented |
| `stochastic/adam` | Bias-corrected adaptive moments, AdamW | Implemented |

## Stochastic optimization

Each constructor creates a fixed-length optimizer holding its own moment
history. The objective, gradient computation and mini-batch selection are
the caller's responsibility. The same recurrence is shared by the native
Go and resident compute implementations using typed operations, not dispatch.

```go
opt, err := adam.New(len(parameters), adam.Options{LearningRate: 0.001})
if err != nil { return err }
err = opt.Step(ctx, parameters, gradient)
```

For resident training on an explicitly opened compute CPU or CUDA device:

```go
opt, err := adam.NewResident(ctx, exec, parameters.Len(),
    adam.Options{LearningRate: 0.001, WeightDecay: 0.01})
if err != nil { return err }
defer opt.Close()
err = opt.Step(ctx, parameters, gradient)
```

The family-specific packages expose `New(n, Options)` and
`NewResident(ctx, exec, n, Options)`. The shared `stochastic.New`/
`NewResident` functions also accept `Config{Kind: ..., ...}`. Defaults:
learning rate 0.01 for SGD/Momentum/AdaGrad or 0.001 for RMSProp/Adam;
momentum/beta1 0.9, RMSProp decay 0.99 or Adam beta2 0.999, epsilon 1e-8.
Zero-valued configuration fields request defaults; positive beta values
must be less than one.

### Update equations

Let p be parameters, g the supplied gradient, eta the learning rate, and
epsilon the stabilizer.

| Algorithm | State / direction d |
| --- | --- |
| SGD | d = g |
| Momentum | m = beta1*m + g; d = m |
| Nesterov-style | m = beta1*m + g; d = g + beta1*m |
| AdaGrad | v = v + g²; d = g / (sqrt(v) + epsilon) |
| RMSProp | v = beta2*v + (1-beta2)*g²; d = g / (sqrt(v) + epsilon) |
| Adam | m = beta1*m + (1-beta1)*g; v = beta2*v + (1-beta2)*g²; d = (m/(1-beta1^t)) / (sqrt(v/(1-beta2^t)) + epsilon) |

The parameter update is p = (1-eta*WeightDecay)*p - eta*d.
WeightDecay is decoupled for all algorithms (Adam with positive decay
is AdamW). The caller supplies averaged gradients if the objective requires
them. The step counter t advances only after successful commit.

- Native `Step` reuses scratch and creates no per-step numerical allocations.
- Resident `Step` enqueues candidates on a private stream and performs device
  finite reductions before committing parameters. Only a small status vector
  is downloaded; parameters, gradients and history remain on the device.
- Invalid input or nonfinite candidate leaves parameters and history intact.
  Backend errors during the final commit may partially modify parameters
  and invalidate the resident optimizer.
- `Steps`, `State` (detached snapshot) and `Reset` expose history. The
  resident snapshot explicitly downloads moment vectors. Restore validates
  shape, finite values and nonnegative second moments, then replaces history.
  The caller must restore matching parameter values and configurations. Parameters are owned
  by the caller, not by the optimizer. Separate state per parameter vector
  (or use an explicitly flattened parameter group).
- Neither optimizer is concurrent-safe. Parameter and gradient storage can
  alias; all gradient reads occur before the parameter write. Callers must
  order other stream accesses and keep views live through Step.

The numerical updates are composed from existing typed kernels; no fused
optimizer-specific PTX is introduced. This is a first-order float64
implementation. Parameter groups, mixed precision,
learning-rate scheduling and higher-order solvers are later work.

Separate objective minimization from nonlinear equation solving
(`algo/numeric/nonlinear`). See [automatic differentiation](../numeric/differentiation/autodiff/README.md)
and [benchmark results](../../benchmarks/learning/README.md).
