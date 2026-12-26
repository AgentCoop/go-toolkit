# Phase 10 — probabilistic and sequence learning

Native Go reference models for exact Gaussian-process regression, approximate
Gaussian-process classification, discrete latent-state sequences, discriminative
sequence labels, Bayesian linear estimation, mean-field variational inference
and linear-Gaussian state-space inference. They reuse the existing native SPD
Cholesky solver and the versioned fitted-model persistence protocol. There are
no new external dependencies or GPU-native kernels in this phase.

## Public APIs

Dense Float64 matrices contain observations in rows and features in columns,
except the explicitly named parameter matrices below. Fits accept a context,
own fitted parameters and do not mutate inputs. Accessors return independent
copies. Read-only predictions may run concurrently; callers must synchronize
any concurrent model replacement through UnmarshalBinary.

| Package | Model / constructor | Key APIs |
| --- | --- | --- |
| `gaussianprocess` | `FitRegression(ctx,x,y,RegressionOptions)` | Predict, PredictDistribution, PredictCovariance, LogMarginalLikelihood |
| `gaussianprocess` | `FitClassification(ctx,x,y,ClassificationOptions)` | Predict, PredictProba, LatentDistribution, Stats |
| `sequence` | `NewHMM(initial,transition,emission)`, `FitHMM(ctx,data,HMMOptions)`, `FitBaumWelch(ctx,initial,data,BaumWelchOptions)` | LogLikelihood, Filter, ForwardBackward, Viterbi, Initial, Transitions, Emissions, Stats |
| `sequence` | `NewCRF(CRFParameters)`, `FitCRF(ctx,x,y,CRFOptions)` | Predict, PredictProba, PredictProbaContext, LogPartition, LogLikelihood, Viterbi, Parameters, Stats |
| `bayes` | `FitBayesianRegression(ctx,x,y,BayesianLinearOptions)` | Predict, PredictDistribution, PosteriorCovariance, Coefficients, Intercept, LogEvidence |
| `bayes` | `FitVariationalRegression(ctx,x,y,VariationalOptions)` | Predict, PredictDistribution, PosteriorCovariance, NoisePosterior, Coefficients, Intercept, Stats |
| `sequence` | `NewStateSpace(StateSpaceOptions)` | InitialState, PredictState, UpdateState, Filter, Smooth, Parameters |
| `algo/probability` | LogAddExp, LogSumExp, Sigmoid, Softplus, Digamma | Stable log-space and positive-real special function arithmetic |

Iterative fit methods return a usable model with
`learning.ErrNoConvergence` if their configured limit is reached, rather than
claiming convergence. Invalid input, cancellation, or factorization failure
returns an error. Models serialize with concrete type-specific kinds and
versioned state; factorizations are rebuilt and validated instead of
serializing executable/device state.

## Gaussian processes

`Kernel{Kind, Variance, LengthScale}` defines isotropic RBF (default), Matérn
3/2, Matérn 5/2, or scaled linear dot-product kernels. Signal variance and
length scale default to one. Stationary kernels are evaluated in the log
domain for improved range. Hyperparameters are fixed by the caller, not
estimated automatically.

Regression prior mean is a constant (default zero); Gaussian observation
variance defaults to 1e-6 and diagonal numerical jitter to 1e-10. Fit forms
K(X,X)+(noise+jitter)I, factors it using native Cholesky, and solves for alpha.
Prediction returns the Gaussian posterior mean and optionally marginal or
joint covariance. Passing observationNoise=true adds observation variance
to the diagonal, never numerical jitter. LogMarginalLikelihood is the exact
Gaussian log evidence for the regularized model.

Binary logistic GP classification accepts labels 0/1. Damped Newton updates
find the latent mode; the Laplace covariance uses B=I+sqrt(W)Ksqrt(W).
The logistic-normal predictive probability uses the approximation
sigmoid(mean/sqrt(1+pi*variance/8)). Stats records posterior mode objective
and approximate log marginal likelihood. The approximation is not exact
classification evidence, and no multiclass GP is included.

Example (training matrix and targets already supplied):

```go
m, err := gaussianprocess.FitRegression(ctx, x, y,
    gaussianprocess.RegressionOptions{
        Kernel: gaussianprocess.Kernel{
            Kind: gaussianprocess.Matern32, LengthScale: 0.8, Variance: 1.5,
        },
        NoiseVariance: 0.04,
    })
if err != nil { return err }
means, variances, err := m.PredictDistribution(query, true)
```

## Hidden Markov models and CRFs

Both model types reuse one internal log-potential chain implementation.
Forward/backward uses stable log-sum-exp; Viterbi uses a max-sum recurrence
with deterministic first-state tie breaking. HMM zero probabilities are
represented internally by negative infinity, not a small arbitrary floor.

**Categorical HMM:** states and symbols are contiguous integers starting at
zero. Initial is K, transition is K×K (previous state row, next state column),
and emission is K×M (state row, observed symbol column). Initial and every
matrix row are categorical distributions. Observations are integer slices;
independent training sequences are passed as [][]int. Filter returns
prefix-conditioned marginals, and ForwardBackward returns smoothed T×K
marginals plus T-1 adjacent K×K pair marginals. Viterbi returns the most likely
joint path and its log joint probability. For a valid but impossible
sequence, LogLikelihood returns -Inf and nil error, and posterior/decoding
return ErrImpossibleSequence.

Baum–Welch fits from supplied initial parameters without mutating them,
normalizing expected initial, transition and emission counts. Pseudocount
(default zero) adds optional smoothing, and a transition/emission row with
no expected counts retains its prior row. Log-likelihood change per
observation is the convergence criterion; positive pseudocounts can change
unregularized likelihood. FitHMM uses positive seeded random starts and
chooses the restart with the highest observed-data likelihood. No state
identification or ordering is guaranteed.

**Linear-chain CRF:** observations are dense T×P feature matrices, one per
sequence. Fit labels are arbitrary integers, sorted into a fixed class
order. Weights is K×P, transitions K×K, bias/start/end are K-vectors.
Train jointly using exact forward-backward expected-feature gradients and
the existing safeguarded full-batch smooth optimizer. The objective is
mean per-token negative conditional log likelihood plus L2 on all
parameters (default .01). Predict returns a Viterbi path; PredictProba
returns each position's normalized marginal, so independent argmaxes
need not form the most probable joint path.

## Bayesian regression and variational inference

Bayesian linear regression uses a zero-mean isotropic Gaussian prior on
weights, including the optional intercept (enabled by default). Known
Gaussian observation variance and prior precision default to one. Posterior
precision is alpha I + beta XᵀX, where beta is reciprocal noise variance.
Posterior mean and marginal predictive variance use Cholesky solves;
PosteriorCovariance explicitly constructs the covariance via solves when
requested. LogEvidence is computed from posterior residual and prior
quadratic forms rather than subtraction of two large quadratic terms.

Variational regression provides a concrete coordinate-ascent mean-field
implementation for unknown observation precision: independent Gaussian
weight prior and Gamma(shape, rate) precision prior, with q(weights)q(beta)
factorization. Gaussian and Gamma coordinate updates use expected residual
energy (including weight uncertainty); Stats reports the evidence lower
bound (ELBO). The returned observation predictive variance uses
E[1/beta]=rate/(shape-1), not 1/E[beta]. If shape ≤ 1 and observation noise is
requested, the variance is undefined and the method returns an error.
This is not a general automatic variational-inference framework; it is a
tested model-specific conjugate coordinate update.

## Linear-Gaussian state-space models

The supplied model is x[t]=F x[t-1]+w[t], y[t]=H x[t]+v[t], with Gaussian
process noise Q and observation noise R. D is state dimension, M observation
dimension. F/Q/P0 are D×D, H is M×D and R is M×M; mean0 has D entries.
Q may be PSD (including zero), while R and P0 must be SPD. A scaled
semidefinite validation tolerates small floating-point cancellation errors.
P0 and mean0 are the prior at t=0.

Kalman filtering uses Cholesky innovation solves, Joseph-form covariance
updates, and Gaussian innovation log likelihoods. Filter returns both
one-step predicted and filtered means and covariance matrices for all times.
PredictState and UpdateState allow streaming inference with caller-owned
state and no retained observation history. UpdateState does not propagate
time; PredictState performs the transition. Smooth runs fixed-interval
Rauch–Tung–Striebel backward smoothing, which additionally requires the
one-step predictive covariances being inverted to be SPD. Process/observation
parameters are supplied, not estimated by EM. Missing observations,
controls, nonlinear dynamics and particle filters are not yet covered.

## Complexity

N = training samples, P = features, K = states/classes, T = sequence length,
I = iterations, D = state dimension, M = observation dimension.

| Operation | Time | Space |
| --- | --- | --- |
| GP regression training | O(N²P + N³) | O(N² + NP) |
| GP classification training | O(N²P + IN³) | O(N² + NP) |
| GP prediction latent mean / marginal variance | O(NP) / O(NP + N²) per query | O(N) scratch |
| HMM forward/backward or Viterbi | O(TK²) | O(TK) working state; public pair marginals O(TK²) |
| Baum–Welch | O(I T K²) per restart | O(TK + K² + KM) where M is symbol count |
| CRF objective + gradient | O(T(K² + KP)) per evaluation | O(TK + K² + KP) |
| Bayesian linear regression | O(NP² + P³) | O(P²) plus input |
| Variational regression | O(I(NP² + P³)) after sufficient-stat construction | O(P²) plus input |
| Kalman filtering/smoothing | O(T(D³ + M³ + D²M + DM²)) | O(TD²) returned history |
| Single Kalman predict/update | Same per-step cost without T | O(D² + M² + DM) |

These are dense reference methods for modest datasets. Exact GP training
scales cubically and stores a dense factor; sparse/inducing-point GP,
hyperparameter optimization, Gaussian/mixed HMM emissions, higher-order CRFs,
general VI, state-space EM and compute acceleration are further work.

## Verification

```sh
go test -count=1 -run '^TestPhase10' ./algo/learning
go test ./algo/learning/sequence ./algo/probability
go test -count=1 ./algo/learning/... ./examples/learning/... ./algo/probability/... ./algo/statistics/... ./ds/matrix/...
go test -race -count=1 -run '^TestPhase10' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase10' -benchtime=100ms -count=3 ./algo/learning
```

Tests include analytic single-observation GP posterior/evidence, binary
classification with far-away uncertainty, brute-force HMM and CRF path
enumeration, finite-difference CRF gradients, likelihood-improving
Baum–Welch, exact Bayesian posterior, ELBO improvement, closed-form Kalman
filter/smoother, long sequences, serialization, corrupt state and
cancellation. Benchmark measurements:
[benchmarks/learning/phase10.txt](../../benchmarks/learning/phase10.txt).
