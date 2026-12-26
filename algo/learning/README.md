# Machine learning

Machine learning algorithms built in Go. Phase 1 implements data preparation,
evaluation, compute-backed linear models, K-Means and PCA. Phase 2 adds
native classical models: nearest neighbors, Naive Bayes, CART, ensembles,
SVM and density estimation. Phase 3 implements general automatic
differentiation and stateful stochastic optimization in the numerical
and optimization packages. Phase 4 adds dense neural networks, resident
training and checkpoints in [nn](nn/README.md). Phase 5 adds convolution,
pooling, normalization, dropout, recurrence, attention, embeddings,
and typed tensor autodiff with reusable allocations. Phase 6 adds [shared ML infrastructure](PHASE6.md): model selection, pipelines, metrics, preprocessing and versioned persistence. Phase 7 adds [classical supervised learning](PHASE7.md): regularized linear models, multiclass SVM and SVR, weighted/randomized trees and exact/histogram boosting. Phase 8 adds [unsupervised learning](PHASE8.md): DBSCAN, hierarchical clustering, full-covariance mixtures, NMF, ICA and anomaly detection. Phase 9 adds [sparse and online learning](PHASE9.md): CSR text features, incremental linear and Bayesian estimators, passive-aggressive learning, mini-batch K-Means, incremental PCA and streaming scaling. Phase 10 adds [probabilistic and sequence learning](PHASE10.md): Gaussian processes, categorical HMM/Baum–Welch, linear-chain CRFs, Bayesian and variational regression, and linear-Gaussian state-space inference. A `.gitkeep` marker denotes a planned directory
with no importable Go package.

The [SMS spam classification demo](../../examples/learning/spam/README.md) integrates text feature extraction, Naive Bayes, resident neural-network training and portable inference on CPU or CUDA.

## Package organization

| Package | Responsibility | Implementation status |
| --- | --- | --- |
| `data` | Dataset access, batch iteration, train/validation/test splits | Random/stratified split, K-fold, grouped and time-series folds, weighted sampling, batches, selection |
| `preprocessing` | Scaling, normalization, encoding and imputation | Standard/min-max/robust/max-abs scaling, quantile transform, L2 normalization, mean/median imputation, label/one-hot encoding, incremental standardization (dense/CSR) |
| [`feature/text`](feature/text/README.md) | Text feature extraction | Unicode tokenization, unigram/bigram counts, TF-IDF and portable fitted vocabulary (dense/CSR) |
| `loss` | Regression, classification and other training objectives | MSE, MAE, Huber, hinge, quantile, log-cosh, binary cross-entropy (probabilities and logits) |
| `metric` | Prediction, classification, clustering and ranking evaluation | Regression, binary/multiclass, ROC-AUC, PR-AUC, log loss, silhouette, ARI and ranking metrics |
| `modelselection` | Cross-validation, model comparison and hyperparameter search | Grid/random search, learning curves |
| `pipeline` | Compose fitted transformations and classifiers/regressors | Fitted chains and typed pipelines |
| `feature` | Numeric feature engineering | Polynomial features and variance selection |
| `persistence` | Versioned fitted-model serialization | Classical models and fitted transforms |
| `calibration` | Probability calibration | Platt and isotonic calibration |
| `inspection` | Model-agnostic inspection | Permutation importance |
| `linear` | Linear, logistic, Ridge, Lasso, Elastic Net and generalized linear models | Ordinary/Ridge least squares, Lasso/Elastic Net, binary and multinomial logistic regression, online SGD and passive-aggressive (dense/CSR) |
| `neighbors` | K-nearest neighbor and radius-based classification and regression | Exact KNN classification/regression, K-neighbor and radius queries |
| `tree` | Decision trees for classification and regression | CART classification and regression, weighted and randomized trees, histogram Newton trees |
| `ensemble` | Bagging, Random Forest, Extra Trees, boosting and stacking | Random Forest, Extra Trees, AdaBoost/SAMME/R2, exact and histogram gradient boosting (classification/regression) |
| `svm` | Linear and kernel support vector machines | Binary and one-vs-one multiclass linear/RBF C-SVM, primal linear SVM, epsilon-SVR |
| `bayes` | Naive Bayes classifiers | Gaussian, Multinomial and Bernoulli Naive Bayes, incremental dense/CSR variants, Bayesian and variational linear regression |
| `gaussianprocess` | Gaussian process regression and classification | Exact GP regression, Laplace binary GP classification, RBF/Matérn/linear kernels |
| `clustering` | K-Means, K-Medoids, DBSCAN, OPTICS, hierarchical and spectral clustering | K-Means, seeded k-means++, multiple restarts, mini-batch K-Means, DBSCAN, hierarchical (single/complete/average/Ward) |
| `decomposition` | PCA, kernel PCA, ICA, NMF and learned low-rank representations | PCA (centered thin SVD), incremental PCA, NMF, FastICA |
| `manifold` | t-SNE, UMAP, Isomap and locally linear embedding | Planned |
| `density` | Kernel density estimation, mixture models and EM-based fitting | Gaussian KDE, diagonal and full-covariance Gaussian mixtures (EM) |
| `anomaly` | Isolation Forest, Local Outlier Factor and anomaly scoring | Isolation Forest, LOF, trimmed covariance |
| `sequence` | Hidden Markov models, conditional random fields and state-space models | Categorical HMM, forward/backward, Viterbi and Baum–Welch, linear-chain CRF, Kalman filter and RTS smoother |
| `recommendation` | Collaborative filtering and recommender-specific models | Planned |
| `semisupervised` | Label propagation and self-training | Planned |
| `reinforcement` | Value-based, policy-gradient and actor-critic methods | Planned |
| [`nn`](nn/README.md) | Neural networks, trainable parameters, layers and training | Sequential/MLP, CNN, RNN/GRU/LSTM, multi-head attention, normalization, dropout, resident training and checkpoints |

Model families may support more than one learning task. For example, linear
models, trees and neighbors can implement both classification and regression;
their shared implementation belongs in the model-family package rather than
separate supervised-learning trees. Statistical decompositions for learning
representations belong here, while general matrix factorization belongs in
`algo/numeric/linalg/decomposition`.

## Architecture

```mermaid
flowchart TD
    A[Applications] --> L[algo/learning]
    L --> M[Model families and neural networks]
    M --> N[Numeric algorithms and autodiff]
    M --> O[Optimization]
    M --> S[Statistics, probability and sampling]
    M --> C[Typed compute operations]
    N --> C
    O --> C
    C --> R[Compute runtime, views and streams]
    R --> CPU[Native CPU backend]
    R --> CUDA[NVIDIA CUDA backend]
```

Arrows express permitted dependencies for implementations, not existing
dependencies. Native implementations may omit compute entirely.

- Reuse [numerical algorithms](../numeric), [optimization](../optimization),
  [statistics](../statistics), [probability](../probability), and
  [sampling](../sampling) rather than reimplementing general mathematical
  primitives in learning packages.
- Reuse [matrix data structures](../../ds/matrix) for host-side storage and
  [compute views](../../compute/view) for typed borrowed device/host views.
  Introduce additional generic data structures under `ds` only when needed.
- Hardware-accelerated algorithms consume [typed numerical operations](../../compute/ops).
  Do not import the dispatch registry or concrete kernel implementations
  from learning algorithms. Explicit device selection, ownership, transfers
  and synchronization follow the [compute runtime](../../compute/README.md).
- Start with a native implementation where useful; add an `accelerated`
  subpackage only when a model has a distinct compute-backed implementation.
  Share mathematical control flow where practical. Do not silently change
  devices or retry a failed kernel on another backend.
- Prefer concrete model types and narrow consumer-defined interfaces. Avoid
  a universal estimator or model interface until established use cases warrant it.
- General optimizers live in [algo/optimization](../optimization/README.md).
  Automatic differentiation lives in
  [algo/numeric/differentiation/autodiff](../numeric/differentiation/autodiff/README.md);
  the existing compute graph schedules numerical work and does not infer derivatives.

## Phase 1 API

All samples are rows and features are columns in a positive-dimensional
`dense.Matrix[float64]`. Models are concrete fitted types, not generic
estimator interfaces. They borrow no input storage, and fitted parameters
are detached from device memory. Phase 1 compute-backed fit functions accept a caller-selected
`*compute.Execution`; no fitting function silently creates a runtime,
changes devices or falls back to another backend. For host data, the fit
function explicitly manages any uploads/downloads and device scratch.

| Function | Training method and limitations |
| --- | --- |
| `linear.FitRegression(ctx, exec, x, y, opts)` | SVD-based GELSS, rank-deficient or underdetermined least squares and ridge. Default intercept is unpenalized. L2 is the coefficient added to squared residual sum. |
| `linear.FitLogistic(ctx, exec, x, labels, opts)` | Binary labels 0/1 with both classes present. Mean BCE + L2*norm(weights)^2/2; conservative fixed full-batch gradient step. The iterative workspace stays resident; gradient norm is read once per iteration. |
| `clustering.FitKMeans(ctx, exec, x, opts)` | Seeded k-means++ starts and Lloyd updates. Distance products run on the chosen device in batches, assignment and centroid updates on host. Empty clusters are reseeded at distant points; identical points may tie to one cluster. |
| `decomposition.FitPCA(ctx, exec, x, opts)` | Centered thin SVD; sample variance (n-1), no automatic standardization. Retains selected components; degenerate eigenspaces are not unique. |

Regression/logistic predictions, PCA transforms and K-Means predictions use
direct native Go on their detached fitted models. There is one shared
compute-backed fitting path for CPU and CUDA, not a second independent
host-only solver. CUDA requires the corresponding registered numerical
kernels, including the numerical PTX module for LAPACK and sigmoid.
Logistic and K-Means return a finite model plus `learning.ErrNoConvergence`
if the iteration limit is reached; other training failures return errors.
Model accessors return copies. Fit does not mutate its input, but callers
must not write the input concurrently.

Example with an explicitly opened CPU device:

```go
ctx := context.Background()
rt, err := compute.New(ctx,
    compute.Options{}.WithBackend(cpu.New()),
    compute.Options{}.WithKernels(cpu.Kernels()))
if err != nil { return err }
defer rt.Close()
dev, err := rt.Open(ctx, device.ID{Kind: device.KindCPU, Driver: "go"})
if err != nil { return err }
exec, err := rt.Execution(dev)
if err != nil { return err }

x, err := dense.New(3, 1, []float64{1, 2, 3})
if err != nil { return err }
model, err := linear.FitRegression(ctx, exec, x, []float64{3, 5, 7},
    linear.RegressionOptions{})
if err != nil { return err }
prediction, err := model.Predict(x) // approximately [3, 5, 7]
```

Register `cuda.New()` and `cuda.Kernels()` and open an eligible CUDA device
to run the same training API. For preprocessing, fit transformers only on
your training rows and reuse the same fitted object on test/validation rows.
`Split` uses a seeded permutation; `StratifiedSplit` preserves each class in both partitions. Scalers, imputers
and encoders return detached transformed data. Nonfinite numeric inputs are
rejected except NaN treated as missing by MeanImputer.

## Phase 2 API

These classical implementations are native Go reference algorithms, not
compute-dispatched wrappers. Fit methods take a context and the same owning
row-major `dense.Matrix[float64]` input as Phase 1, but do not require a
`*compute.Execution`. This avoids establishing a GPU runtime for
branch-heavy algorithms and small problems. The algorithms do not mutate their
inputs or retain borrowed storage. Prediction can be called concurrently on a
fitted model; callers must not concurrently modify query input.

| Package | Fit function | Method |
| --- | --- | --- |
| `neighbors` | `FitIndex(ctx, x, metric)` | Exact K-neighbors using a bounded heap; radius queries |
| | `FitClassifier(ctx, x, labels, Options)` | KNN, uniform or inverse-distance votes |
| | `FitRegressor(ctx, x, y, Options)` | KNN, weighted target mean |
| `bayes` | `FitGaussian(ctx, x, labels, GaussianOptions)` | Empirical prior, feature means and floored population variances |
| | `FitMultinomial(ctx, x, labels, CountOptions)` | Nonnegative counts, additive smoothing |
| | `FitBernoulli(ctx, x, labels, CountOptions)` | Binary features, additive smoothing |
| `tree` | `FitClassifier(ctx, x, labels, Options)` | CART, weighted Gini decrease |
| | `FitRegressor(ctx, x, y, Options)` | CART, squared error reduction |
| `ensemble` | `FitForestClassifier(ctx, x, labels, ForestOptions)` | Bootstrap CART, average leaf probabilities |
| | `FitForestRegressor(ctx, x, y, ForestOptions)` | Bootstrap CART, average predictions |
| | `FitGradientBoostingRegressor(ctx, x, y, BoostingOptions)` | Stage-wise residual trees, squared-error objective |
| `svm` | `FitClassifier(ctx, x, labels, Options)` | Soft-margin binary C-SVM, linear or Gaussian RBF kernel |
| `density` | `FitKDE(ctx, x, KDEOptions)` | Exact isotropic Gaussian KDE |
| | `FitGaussianMixture(ctx, x, MixtureOptions)` | Diagonal-covariance Gaussian mixture, EM with seeded restarts |

### Shapes and conventions

- `x` contains N rows (samples), P columns (features). Predictions must have
  the same P columns. Classification labels are arbitrary integers with
  length N; regression targets are finite float64 values with length N.
- `Predict` returns one label or target per input row. Multiclass
  `PredictProba` returns an N-by-C matrix in sorted `Classes()` order.
  Exact ties select the smallest label; SVM uses the positive class at zero
  margin, and GMM uses the first component in a tie. SVM requires exactly
  two classes and exposes margins rather than calibrated probabilities.
- KNN supports Euclidean/Manhattan distance; equal distances favor smaller
  original row indices. With inverse-distance weights, only exact matches
  contribute when present. Radius search can return an empty result.
- Naive Bayes and Gaussian mixtures normalize log likelihoods using
  log-sum-exp. KDE and GMM provide `ScoreSamples` (natural log density)
  and `Density` (density, not classification probability).
- Gaussian-mixture probability columns correspond to component indices, not
  class labels; their order is arbitrary. A zero-responsibility component
  may remain at zero weight. SVM and GMM return a model with
  `learning.ErrNoConvergence` if convergence is not achieved; inspect
  `Stats()` on that model. Other training failures return errors.
- Forests use independent seeded bootstrap draws and per-node random feature
  subsets. `Workers=0` uses up to GOMAXPROCS workers, bounded by tree count;
  `Workers=1` trains sequentially. Results are identical across worker
  counts. Set `Tree.MaxFeatures` to P for classical bagging.
- All models reject nonfinite inputs. Multinomial features must be
  nonnegative and Bernoulli features binary. Fit preprocessing on training
  data only; models do not implicitly standardize features.

Example (no runtime or device setup needed):

```go
ctx := context.Background()
x, err := dense.New(4, 2, []float64{-2, -1, -1, -2, 1, 2, 2, 1})
if err != nil { return err }
model, err := ensemble.FitForestClassifier(ctx, x, []int{0, 0, 1, 1},
    ensemble.ForestOptions{Trees: 32, Seed: 42})
if err != nil { return err }
labels, err := model.Predict(x)
if err != nil { return err }
probabilities, err := model.PredictProba(x)
```

### Complexity and acceleration candidates

| Family | Reference behavior | Natural acceleration target |
| --- | --- | --- |
| KNN | O(NP + N log K) per query, O(K) heap storage | Batched distances and top-k |
| Naive Bayes | O(NP) fitting; O(CP) per query | Batched sufficient statistics and scores |
| CART | Sorting feature candidates at each node, greedy recursive growth | Histogram/sketch-based split evaluation |
| Forest | Independent bootstrapped trees, parallel CPU fitting | Batched histogram-based trees |
| Gradient boosting | Sequential stages, CART residual regression | Histogram split evaluation |
| SVM | O(N²P) dense Gram construction, O(N²) storage; O(N) per SMO update | Tiled Gram matrix and kernel cache; primal linear solver |
| KDE | O(NP) per exact query | Batched distances, Gaussian transform and reduction |
| GMM | O(NCP) per EM iteration for C components, O(NC) responsibilities | Batched log likelihoods, reductions and weighted statistics |

Phase 2 intentionally does not implement GPU versions, approximate neighbor
indices, radius-based estimators, boosting classifiers, Extra Trees, stacking,
multiclass SVM/SVR, or full-covariance Gaussian mixtures. Those are follow-up
extensions, not hidden backend fallbacks. Phase 3 provides reusable first-order
[automatic differentiation](../numeric/differentiation/autodiff/README.md)
and [stochastic optimization](../optimization/README.md) for neural network training. Phase 4 reuses these foundations.

## Tests and benchmarks

```sh
go test ./algo/learning/... ./ds/matrix/dense
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 -run TestPhase1Backends ./algo/learning
python3 scripts/test.py benchmark --package ./algo/learning --bench '^BenchmarkPhase1Fit$' --benchtime 100ms --bench-count 3
go test -count=1 -run '^TestPhase2' ./algo/learning
python3 scripts/test.py benchmark --package ./algo/learning --bench '^BenchmarkPhase2$' --benchtime 100ms --bench-count 3
go test ./algo/numeric/differentiation/autodiff/... ./algo/optimization/stochastic/...
go test ./algo/learning/nn/...
go test -count=1 -run '^TestPhase8' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase8' -benchtime=100ms -count=3 ./algo/learning
go test -count=1 -run '^TestPhase9' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase9' -benchtime=100ms -count=3 ./algo/learning
go test -count=1 -run '^TestPhase10' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase10' -benchtime=100ms -count=3 ./algo/learning
go test -count=1 -run '^TestPhase11' ./algo/learning/nn
go test -run '^$' -bench '^BenchmarkPhase11' -benchmem -benchtime=100ms ./algo/learning/nn
```

The [benchmark report](../../benchmarks/learning/README.md) records real
Phase 1 CPU/CUDA fitting measurements, including transfers and workspace
allocation, Phase 2 native CPU fitting and batched inference measurements,
Phase 3 resident autodiff/optimizer timings, and Phase 4 end-to-end MLP
training step measurements.
The current reference SVD implementations have limited parallelism;
small problems or host-controlled iterations may favor CPU.

## Implementation roadmap

1. **Implemented:** dataset splitting, preprocessing, metrics and loss functions; linear
   regression, binary logistic regression, K-Means and PCA.
2. **Implemented (reference catalog):** exact neighbors, three Naive Bayes
   variants, CART, Random Forest and gradient boosting regression, binary
   C-SVM and Gaussian KDE/diagonal GMM.
3. **Implemented:** scalar forward/reverse AD, compute-backed dense matrix
   reverse AD, native and resident SGD, momentum/Nesterov, AdaGrad, RMSProp
   and Adam/AdamW.
4. **Implemented:** resident parameters, dense layers, activations,
   initialization, sequential/MLP models, mini-batch training and checkpoints.
5. **Implemented:** convolutional, recurrent and attention models; tensor autodiff.
6. **Implemented:** [ML infrastructure](PHASE6.md), including model selection,
   metrics, preprocessing, pipelines, model persistence, calibration and inspection.
7. **Implemented:** [classical supervised learning](PHASE7.md), including Lasso,
   Elastic Net, multinomial logistic, linear/multiclass SVM, SVR, Extra Trees,
   AdaBoost, and exact/histogram gradient boosting.
8. **Implemented:** [unsupervised learning](PHASE8.md), including DBSCAN, hierarchical clustering, full-covariance Gaussian mixtures, NMF, FastICA, Isolation Forest, LOF and trimmed robust covariance.
9. **Implemented:** [sparse and online learning](PHASE9.md), including sparse text features, online SGD, passive-aggressive, incremental Naive Bayes, mini-batch K-Means, incremental PCA and streaming standardization.
10. **Implemented:** [probabilistic and sequence learning](PHASE10.md), including exact GP regression, Laplace GP classification, HMM/Baum–Welch, linear-chain CRFs, Bayesian/variational regression and Kalman filtering/RTS smoothing.
11. **Implemented:** [advanced neural network composition and transformers](PHASE11.md), including layer DAGs, residuals, positions/RoPE, encoder-only/decoder-only networks, KV caching, sampling, gradient accumulation, learning-rate schedules and FP32/64 mixed precision.
12. Compute optimization.
13. Representation and generative learning.
14. Recommendation and semi-supervised learning.
15. Reinforcement learning.

When implementing a package, remove its `.gitkeep`, document data shapes,
mutation, model ownership, randomness and numerical behavior, and add tests.
For accelerated implementations, compare native/compute CPU and available CUDA
results against the same numerical references before measuring performance.
