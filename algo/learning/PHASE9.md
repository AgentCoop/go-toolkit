# Phase 9 — sparse and online learning

Phase 9 introduces incremental estimators and sparse feature processing.
All fitting is native Go except incremental PCA's SVD, which uses the existing
compute execution backend. No new external dependencies or alternate sparse
matrix container are introduced.

## Public APIs

Dense inputs are Float64 row-major matrices, observations by features.
Sparse inputs are the canonical immutable
[`csr.Matrix[float64]`](../../ds/matrix/sparse/csr/README.md), where omitted
coordinates are zero. Training and prediction never mutate caller input.

| Package | Constructor / API | Input |
| --- | --- | --- |
| `ds/matrix/sparse/csr` | `FromDense`, `(*Matrix).Dense` | Dense ↔ CSR |
| `feature/text` | `Vectorizer.TransformSparse(ctx, documents, mode)` | Text → CSR |
| `linear` | `NewOnlineRegressor(features, OnlineOptions)` | Dense / CSR |
| `linear` | `NewOnlineLogistic(features, OnlineOptions)` | Dense / CSR |
| `linear` | `NewPassiveAggressiveClassifier(features, PassiveAggressiveOptions)` | Dense / CSR |
| `linear` | `NewPassiveAggressiveRegressor(features, PassiveAggressiveOptions)` | Dense / CSR |
| `bayes` | `NewOnlineGaussian(features, classes, GaussianOptions)` | Dense / CSR |
| `bayes` | `NewOnlineMultinomial(features, classes, CountOptions)` | Dense / CSR |
| `bayes` | `NewOnlineBernoulli(features, classes, CountOptions)` | Dense / CSR |
| `clustering` | `NewMiniBatchKMeans(features, MiniBatchOptions)`, `FitMiniBatchKMeans(ctx,x,opts)` | Dense |
| `decomposition` | `NewIncrementalPCA(features, IncrementalPCAOptions)` | Dense + compute execution |
| `preprocessing` | `NewOnlineStandardScaler(features, OnlineStandardScalerOptions)` | Dense / CSR |
| `algo/statistics` | `Moments.Add`, `Merge`, `Snapshot`, `RestoreMoments` | Streaming scalar values |

All online estimators provide `PartialFit`; CSR-capable estimators also have
`PartialFitSparse`. PCA takes an additional `*compute.Execution` for updates.
Predictors expose `Predict` and where supported `PredictSparse`;
probabilistic classifiers expose `PredictProba` and `PredictProbaSparse`.
Linear and PA estimators expose coefficient copies, intercept and samples
seen. Classification uses 0/1 for logistic and PA; Naive Bayes supports
declared arbitrary integer class labels in sorted order.

Each PartialFit is an atomic mutable update: errors, including cancellation
and nonfinite arithmetic, leave the prior state unchanged. Updates on a
single model and predictions concurrent with updates must be externally
synchronized. Concurrent read-only prediction is supported. Input batches are
not retained. Prediction before the first successful training update returns
`learning.ErrNotFitted`. Constructors may be checkpointed before training,
and initialized models retain all sufficient statistics, optimizer counters,
lazy regularization scale and options needed to resume updates. Persistence
uses the existing versioned binary interface with the caller-selected model
type. The default persistence read limit is 64 MiB; callers can explicitly
raise it for large-vocabulary models.

## Sparse text classification

Freeze the vocabulary on training text, and encode later messages in the
same feature space. Unknown tokens become implicit zeros. Counts and
smoothed, L2-normalized TF-IDF match dense Transform exactly up to
floating-point rounding.

```go
v, err := text.Fit(ctx, trainingDocuments, text.Options{Bigrams: true})
if err != nil { return err }
m, err := linear.NewOnlineLogistic(v.Len(), linear.OnlineOptions{
    LearningRate: 0.1, L2: 0.001,
})
if err != nil { return err }
for _, batch := range batches {
    x, err := v.TransformSparse(ctx, batch.Documents, text.TFIDF)
    if err != nil { return err }
    if err := m.PartialFitSparse(ctx, x, batch.Labels); err != nil {
        return err
    }
}
queries, err := v.TransformSparse(ctx, newDocuments, text.TFIDF)
if err != nil { return err }
labels, err := m.PredictSparse(queries)
```

For checkpointing, persist both the fitted vectorizer and estimator. The
vocabulary column assignment must be unchanged on resume.

## Numerical algorithms

- **Online SGD:** squared-loss regression or stable-sigmoid binary
  cross-entropy, one observation per update, step
  `LearningRate/sqrt(1+Decay*SamplesSeen)`. Defaults: rate .01, zero decay
  and zero L2. L2 shrinks only coefficients, represented as a global lazy
  multiplicative scale so sparse updates do not sweep all features for
  each sample. Renormalization is occasional. Batch copies are O(P);
  feature scaling and rate selection remain the caller's responsibility.
- **Passive-aggressive:** PA-I clips the hinge or epsilon-insensitive
  update to C; PA-II uses a quadratic slack penalty. C defaults to 1.
  The intercept, if enabled, is an additional constant feature in the norm.
  No update when loss is zero. Prediction uses the margin sign, not a
  calibrated probability. Binary labels are 0 and 1.
- **Online Naive Bayes:** retains class counts and feature counts for
  multinomial/Bernoulli and per-class Welford sufficient statistics for
  Gaussian. Classes declared at construction but not yet seen have zero
  prior. Smoothing/floors match the batch classifiers. Multinomial and
  Bernoulli visit nonzeros, with a precomputed absent-feature baseline for
  Bernoulli. Gaussian must process implicit zero values for its means and
  variances. Parameter/log-probability arrays are dense O(CP), not sparse.
- **Mini-batch K-Means:** first batch uses seeded K-Means++ seeding and must
  contain at least K rows. Assign against frozen pre-batch centroids, then
  merge observations using cumulative per-cluster counts. Unassigned
  centroids retain their locations; no automatic reseeding. The full-data
  helper shuffles batched passes with a fixed budget (default 10 epochs,
  batch size max(256,K)). No convergence claim or stored historical labels.
- **Incremental PCA:** compact SVD update of prior retained singular directions,
  centered new observations and the between-batch Chan mean correction.
  Represent prior scatter and correction as symmetric +/- rows, allowing
  reuse of the compute-backed centered PCA. With all P components, preserves
  full scatter up to numerical roundoff; with K < P, previously discarded
  directions cannot be recovered exactly. Tracks true total variance from
  streaming moments, so explained ratios need not sum to one. Constant
  streams use a deterministic coordinate basis without an SVD. Only the
  compact summary is transferred for a nonconstant update.
- **Streaming standardization:** Welford/Chan moments, population variance,
  unit scale for constant columns. CSR fitting merges explicit values
  with implicit zero blocks in O(NNZ+P). CSR transformation requires
  `NoCenter: true`, since subtracting a nonzero mean would densify a row;
  dense centering and inverse transformation are supported.
- **Moments:** scalar count, mean, sum of squared deviations (M2), min/max,
  finite transactional addition and pairwise merge. Empty population
  variance and sample variance with fewer than two observations return NaN.
  The zero value is an empty accumulator.

## Complexity

B = batch size, P = features, C = classes, K = retained components/clusters,
Z = stored nonzero entries. Models retain no full raw training history.

| Operation | Time per update / query batch | Persistent model |
| --- | --- | --- |
| Dense SGD / PA | O(BP) | O(P) |
| CSR SGD / PA | O(Z+P) update; O(Z+B) prediction | O(P) |
| Count Naive Bayes CSR | O(Z+CP) update; O(C(Z+B)) predict | O(CP) |
| Gaussian Bayes | O(BP+CP) update | O(CP) |
| Mini-batch K-Means | O(BKP), after initialization | O(KP) |
| Incremental PCA | thin SVD of (B+2K+2)×P compact matrix | O(KP+P) |
| Streaming scaler CSR | O(Z+P) update; O(Z+P) transform | O(P) |

CSR coefficients/statistics remain dense; sparse feature storage and access
are the primary gains. The dense and CSR paths both copy fitted parameters
at a batch boundary for atomicity. Large-vocabulary CSR inputs avoid the
O(BP) feature allocation. Incremental PCA intentionally trades repeated
factorization for bounded working memory; it is not guaranteed faster than
one full batch SVD.

## Verification

```sh
go test -count=1 -run '^TestPhase9' ./algo/learning
go test -count=1 ./algo/learning/... ./examples/learning/... ./algo/statistics/... ./ds/matrix/...
go test -race -count=1 -run '^TestPhase9' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase9' -benchtime=100ms -count=3 ./algo/learning
```

Tests cover dense/CSR parity, exact batch and online sufficient statistics,
analytical PA updates, shifted-batch PCA scatter, save/resume, malformed
state, cancellation, empty sparse rows and a four-million-column CSR model.
Raw timings: [benchmarks/learning/phase9.txt](../../benchmarks/learning/phase9.txt).

Future work: hashed feature vocabularies, multiclass online margin/softmax
optimization, sparse model coefficients, FTRL, online trees, approximate
incremental SVD and explicit drift detection.
