# Machine learning

Machine learning algorithms built in Go on the typed compute API. Phase 1
implements data preparation, evaluation, linear models, K-Means and PCA.
A `.gitkeep` marker still denotes a planned directory with no importable Go
package. Other model families are planned.

## Package organization

| Package | Responsibility | Phase 1 status |
| --- | --- | --- |
| `data` | Dataset access, batch iteration, train/validation/test splits | Split, batches, selection |
| `preprocessing` | Scaling, normalization, encoding and imputation | Standard/min-max scaling, L2 normalization, mean imputation, label/one-hot encoding |
| `feature` | Feature extraction, selection and transformations | Planned |
| `loss` | Regression, classification and other training objectives | MSE, MAE, Huber, binary cross-entropy (probabilities and logits) |
| `metric` | Prediction, classification, clustering and ranking evaluation | MSE, MAE, RMSE, R², accuracy, binary confusion metrics, ROC-AUC |
| `modelselection` | Cross-validation, model comparison and hyperparameter search | Planned |
| `linear` | Linear, logistic, Ridge, Lasso, Elastic Net and generalized linear models | Ordinary/Ridge least squares, binary logistic regression |
| `neighbors` | K-nearest neighbor and radius-based classification and regression | Planned |
| `tree` | Decision trees for classification and regression | Planned |
| `ensemble` | Bagging, Random Forest, Extra Trees, boosting and stacking | Planned |
| `svm` | Linear and kernel support vector machines | Planned |
| `bayes` | Naive Bayes classifiers | Planned |
| `gaussianprocess` | Gaussian process regression and classification | Planned |
| `clustering` | K-Means, K-Medoids, DBSCAN, OPTICS, hierarchical and spectral clustering | K-Means, seeded k-means++, multiple restarts |
| `decomposition` | PCA, kernel PCA, ICA, NMF and learned low-rank representations | PCA (centered thin SVD) |
| `manifold` | t-SNE, UMAP, Isomap and locally linear embedding | Planned |
| `density` | Kernel density estimation, mixture models and EM-based fitting | Planned |
| `anomaly` | Isolation Forest, Local Outlier Factor and anomaly scoring | Planned |
| `sequence` | Hidden Markov models and conditional random fields | Planned |
| `recommendation` | Collaborative filtering and recommender-specific models | Planned |
| `semisupervised` | Label propagation and self-training | Planned |
| `reinforcement` | Value-based, policy-gradient and actor-critic methods | Planned |
| [`nn`](nn/README.md) | Neural networks, trainable parameters, layers and training | Planned |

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
are detached from device memory. Fit functions accept a caller-selected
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
Split uses a seeded permutation and no stratification; scalers, imputers
and encoders return detached transformed data. Nonfinite numeric inputs are
rejected except NaN treated as missing by MeanImputer.

## Tests and benchmarks

```sh
go test ./algo/learning/... ./ds/matrix/dense
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 -run TestPhase1Backends ./algo/learning
python3 scripts/test.py benchmark --package ./algo/learning --bench '^BenchmarkPhase1Fit$' --benchtime 100ms --bench-count 3
```

The [benchmark report](../../benchmarks/learning/README.md) records real
CPU/CUDA fitting measurements, including transfers and workspace allocation.
The current reference SVD implementations have limited parallelism;
small problems or host-controlled iterations may favor CPU.

## Implementation roadmap

1. **Implemented:** dataset splitting, preprocessing, metrics and loss functions; linear
   regression, binary logistic regression, K-Means and PCA.
2. Classical model catalog: neighbors, Bayes, trees, ensembles, SVM and density.
3. Automatic differentiation and stochastic optimization.
4. Neural network fundamentals: parameters, layers, training and MLPs.
5. Convolutional, recurrent and attention models; specialized kernels where
   profiling indicates a benefit.
6. Additional sequence, recommendation, semi-supervised and reinforcement models.

When implementing a package, remove its `.gitkeep`, document data shapes,
mutation, model ownership, randomness and numerical behavior, and add tests.
For accelerated implementations, compare native/compute CPU and available CUDA
results against the same numerical references before measuring performance.
