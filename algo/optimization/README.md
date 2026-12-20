# Optimization

General-purpose objective minimization and search algorithms. The same
optimizers may be used for machine learning and other numerical algorithms.

| Package | Planned responsibility |
| --- | --- |
| `linear` | Linear programming |
| `integer` | Integer and mixed-integer optimization |
| `constraint` | Constraint propagation and constrained search |
| `heuristic` | Metaheuristic and population-based search |
| `nonlinear/gradient` | Full-gradient descent, conjugate gradient for minimization, line search |
| `nonlinear/quasinewton` | BFGS and L-BFGS |
| `nonlinear/derivativefree` | Derivative-free objective minimization |
| `stochastic/sgd` | Stochastic and mini-batch gradient descent |
| `stochastic/momentum` | Momentum and Nesterov-style updates |
| `stochastic/adagrad` | Adaptive gradient updates |
| `stochastic/rmsprop` | Running-square adaptive updates |
| `stochastic/adam` | Adam and related adaptive moment updates |

These are reserved directories, not implemented packages. Optimization
algorithms should consume objective and gradient contracts defined by their
use cases, not neural network types. Reuse numerical differentiation and
linear algebra where appropriate; keep any compute-backed implementation
dependent on typed operations rather than kernel registration.

Separate objective minimization from nonlinear equation solving
(`algo/numeric/nonlinear`). Keep optimizer state and convergence policy
distinct from learned model parameters.
