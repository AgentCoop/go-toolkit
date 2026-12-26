# Phase 7 — Classical supervised learning

Phase 7 adds native Go classical learners and reuses the fitted state envelope
from Phase 6. Samples are rows, features are columns, labels are arbitrary
integers with sorted class order. Existing compute-backed linear regression,
binary logistic, classical SVM, CART, and exact boosting APIs stay compatible.
There is no runtime creation, implicit device selection, or GPU fallback in
these new native algorithms.

## Linear models

| Fit API | Objective and training |
| --- | --- |
| `linear.FitLasso(ctx, x, y, LassoOptions)` | Cyclic coordinate descent with soft thresholding |
| `linear.FitElasticNet(ctx, x, y, ElasticNetOptions)` | Mean half-squared error + Alpha*(L1Ratio*L1 + (1-L1Ratio)*L2²/2) |
| `linear.FitMultinomialLogistic(ctx, x, labels, MultinomialOptions)` | Stable multinomial softmax cross-entropy + L2*sum(W²)/2 |
| `linear.FitMulticlassLogistic` | Alias for multinomial (not one-vs-rest) fitting |

ElasticNet centers columns and targets when fitting an intercept, but does not
standardize features. Alpha=0 is unregularized, L1Ratio=1 is Lasso and
L1Ratio=0 is ridge. Its L2 convention uses the **mean** squared objective;
the existing `FitRegression` Ridge API uses the sum of squared residuals.
Stats report the maximum coordinate KKT residual.

Multinomial logistic coefficients are a C-by-P matrix (one row per class).
PredictProba returns N-by-C probabilities in Classes order. The optimizer is
native full-batch gradient descent with Armijo line search and a safeguarded
Barzilai-Borwein trial step. Fit defaults to 2000 iterations and tolerance
1e-6 (absolute gradient infinity norm). All trained intercepts are unpenalized.
These iterative fit functions return the last finite model and
`learning.ErrNoConvergence` on iteration limit or numerical stagnation.

## Support vector machines

- `svm.FitLinearClassifier`: one-vs-rest primal squared-hinge SVM; each head
  minimizes ||w||²/2 + C/(2N)*sum(max(0, 1-y*f(x))²). This differs deliberately
  from the existing sum-loss kernel C-SVM. No dense Gram matrix is allocated;
  model parameters and solver workspace scale with classes/features.
- `svm.FitMulticlassClassifier`: one-vs-one binary kernel SVMs in lexical class
  pair order, either linear or RBF; prediction votes, with ties selecting the
  smallest label. No calibrated probabilities are claimed.
- `svm.FitRegressor(ctx, x, y, SVROptions)`: epsilon-insensitive kernel SVR.
  The signed dual variables solve
  betaᵀ*K*beta/2 - yᵀ*beta + Epsilon*sum(abs(beta)),
  subject to sum(beta)=0 and abs(beta_i)<=C. Pair coordinate updates minimize
  along the exact piecewise-quadratic direction; intercept comes from the
  KKT bounds. Linear models cache primal weights; RBF models retain support
  vectors. Training requires O(N²) Gram matrix storage.
  Epsilon=0 is valid; C, Gamma, tolerance and max iterations follow C-SVM
  defaults. Stats report a dual KKT gap. All supported iterative SVM fits may
  return a usable model alongside `ErrNoConvergence`.

## Trees and ensembles

| Fit API | Implementation |
| --- | --- |
| `tree.FitWeightedClassifier` | Nonnegative sample weights in Gini impurity and leaf probabilities; zero-weight observations excluded |
| `tree.FitExtraClassifier/Regressor` | One uniformly random threshold per candidate feature per node; best valid impurity reduction |
| `ensemble.FitExtraTreesClassifier/Regressor` | Parallel randomized trees; default full training set, optional bootstrap or subsampling |
| `ensemble.FitAdaBoostClassifier` | Weighted CART-based multiclass SAMME |
| `ensemble.FitAdaBoostRegressor` | AdaBoost.R2 with weighted resampling, normalized absolute error and weighted median prediction |
| `ensemble.FitGradientBoostingClassifier` | Multinomial log-loss negative-gradient exact CART, one tree per class per stage |
| `ensemble.FitHistogramGradientBoostingRegressor` | Squared-loss second-order histogram boosting |
| `ensemble.FitHistogramGradientBoostingClassifier` | Multinomial loss, diagonal Hessian approximation, one histogram tree per class per stage |

Extra Trees use the same fitted forest representation and deterministic worker
scheduling as Random Forests. AdaBoost defaults to 50 stages and learning rate
1; classification uses depth-1 stumps and regression depth-3 trees. AdaBoost
may stop early once a learner is perfect or a subsequent learner does not beat
chance. If no learner qualifies it returns `ErrNoConvergence` without a model.
SAMME PredictProba returns normalized vote fractions, not calibrated posterior
probabilities. Classifier scores can be calibrated on validation data using
Phase 6.

Both gradient boosting classifiers start with log empirical class priors and
compute every class's gradients from the same pre-stage probabilities.
The exact model uses first-order residual trees; the histogram model uses
positive diagonal Hessians, floored at 1e-12, and defaults to limiting each
Newton leaf to magnitude 5. The latter is not a full multinomial Hessian solver.
Histogram boosting shares the existing fitted gradient boosting model types;
fit provenance and bins are not needed for inference and are not serialized.

## Histogram architecture

```mermaid
flowchart TD
    X[Raw training features] --> B[Fit quantile cuts once]
    B --> C[Row-major uint16 bin codes]
    Y[Targets] --> G[Gradient and Hessian per stage]
    C --> H[Per-node bin histograms]
    G --> H
    H --> S[Prefix/suffix moments and split gain]
    S --> T[Newton leaf values and raw feature thresholds]
    T --> U[Update ensemble scores]
    U --> G
    T --> P[Detached predictor on raw features]
```

`tree.FitBinner` selects observed boundaries; small-cardinality features
retain all distinct cuts. MaxBins is 2..65536 (default 255). Codes are immutable
and shared for all stages. `tree.FitHistogramNewton` requires strictly positive
Hessians and takes negative loss gradients. It uses gradient/Hessian sums
and count constraints, L2 regularization of leaf values, minimum gain and
optional leaf clipping. The model stores raw split thresholds, so inference
does not need binning. Feature sorting is done once during binning, not at
every node. Histogram subtraction and GPU kernels are future optimizations.
Nonfinite feature/target data are rejected; there is no missing-value routing,
categorical-feature handling or early stopping in this reference implementation.

## Example

```go
m, err := ensemble.FitHistogramGradientBoostingClassifier(ctx, x, labels,
    ensemble.HistogramBoostingOptions{
        Stages: 50, LearningRate: 0.1, MaxBins: 64,
        Tree: tree.HistogramOptions{MaxDepth: 3, L2: 1},
    })
if err != nil { return err }
p, err := m.PredictProba(x)
if err != nil { return err }
_ = p

// Store via the Phase 6 persistence format.
err = persistence.Save(writer, m)
if err != nil { return err }

var restored ensemble.GradientBoostingClassifier
err = persistence.Load(reader, &restored, 0)
```

All new models implement the Phase 6 binary state codec with detached
parameters, version/type checks, shape and numeric validation, and assignment
only after successful decode. Native CPU fits can be used from existing
`modelselection` and `pipeline` APIs.

## Tests and benchmarks

```sh
go test -count=1 -run '^TestPhase7' ./algo/learning
go test -count=1 ./algo/learning/... ./examples/learning/...
go test -race -count=1 -run '^TestPhase7' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase7GradientBoosting$' -benchtime 200ms -count=3 ./algo/learning
```

The benchmark uses seeded synthetic data, eight input features, 16 depth-3 trees,
learning rate .15 and 64 histogram bins. Training times include initial
binning; prediction and training MSE evaluation are outside the timer.
See [benchmark results](../../benchmarks/learning/README.md).
