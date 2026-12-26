# Phase 8 — unsupervised learning

Phase 8 adds native Go reference implementations of density-based and
hierarchical clustering, full-covariance mixtures, nonnegative matrix
factorization, independent component analysis, and anomaly detection.
All fitted models implement the versioned binary persistence contract from
[Phase 6](PHASE6.md). No external dependencies are required.

## Public APIs

All data matrices are finite Float64 with observations in rows and features
in columns. Fitting does not mutate caller-owned inputs. Model accessors
return independent copies; prediction can be called concurrently on a fitted
model (do not concurrently replace it by unmarshalling). Fit methods take
a context and check cancellation during their iterative work. An iterative
model that reaches its limit returns a usable fitted model together with
`learning.ErrNoConvergence`; callers decide whether to accept it.

| Package | Fit function | Fitted API |
| --- | --- | --- |
| clustering | `FitDBSCAN(ctx,x,DBSCANOptions)` | Labels, ClusterCount, CoreIndices, CoreSamples, Predict |
| clustering | `FitAgglomerative(ctx,x,AgglomerativeOptions)` | Merges, Cut(k), CutDistance, Labels, ClusterCount |
| density | `FitFullGaussianMixture(ctx,x,FullMixtureOptions)` | Means, Covariances, Weights, Stats, Predict, PredictProba, ScoreSamples, Density |
| decomposition | `FitNMF(ctx,x,NMFOptions)` | Components, TrainingWeights, Transform, TransformContext, InverseTransform, Stats |
| decomposition | `FitICA(ctx,execution,x,ICAOptions)` | Mean, Components, Mixing, Transform, InverseTransform, Stats |
| anomaly | `FitIsolationForest(ctx,x,IsolationOptions)` | TreeCount, ScoreSamples, ScoreSamplesContext, Predict, Threshold |
| anomaly | `FitLOF(ctx,x,LOFOptions)` | TrainingScores, TrainingLabels, ScoreSamples, ScoreSamplesContext, Predict, Threshold |
| anomaly | `FitRobustCovariance(ctx,x,RobustCovarianceOptions)` | Mean, Covariance, Support, Stats, ScoreSamples, ScoreSamplesContext, Predict, Threshold |

Example (given a context and dense training matrix):

```go
db, err := clustering.FitDBSCAN(ctx, x, clustering.DBSCANOptions{
    Epsilon: 0.4, MinSamples: 5,
})
// Handle err first. Labels uses -1 for noise.
forest, err := anomaly.FitIsolationForest(ctx, x, anomaly.IsolationOptions{
    Trees: 100, Seed: 42, Contamination: 0.05,
})
// Handle err first. ScoreSamples returns higher values for more anomalous rows.
scores, err := forest.ScoreSamples(x)
```

## Algorithms and numerical properties

- **DBSCAN:** inclusive radius, exact Euclidean or Manhattan neighborhoods;
  MinSamples includes the observation itself (default 5), and epsilon zero
  groups exact duplicates. The first discovered cluster owns an ambiguous
  border member. Predict assigns a query to the nearest fitted core within
  epsilon or returns -1, not a reclustering operation.
- **Agglomerative clustering:** complete dendrogram with single, complete,
  size-weighted average and Ward linkage (Ward requires Euclidean distance).
  A merge of two nodes creates ID N+mergeIndex. Height uses the usual Ward
  sqrt(2*increase in SSE) convention. Labels are remapped by original row
  order. Cut by any count or inclusive distance without refitting. This
  model is transductive: there is no out-of-sample Predict.
- **Full GMM:** EM with random distinct initial centers, log-sum-exp
  posterior normalization, seeded restarts, and ridge covariance (default
  1e-6 in squared feature units). Covariances use population normalization;
  empty components receive zero mixture weight. Fit maximizes mean log
  likelihood heuristic; ridge means unregularized likelihood need not
  increase on every step. ScoreSamples returns log density (larger means more
  likely), not an anomaly score. Density exponentiates the log density.
- **NMF:** alternating nonnegative least-squares coordinate descent minimizes
  the Frobenius reconstruction error of X ≈ W*H. Components is K×P,
  TrainingWeights is N×K. Inputs must be nonnegative; scaling by the maximum
  feature magnitude protects the fitting arithmetic. Transform solves
  for new W with H fixed. InverseTransform multiplies weights by the learned
  basis. Zero matrices are supported; initialization and restarts are seeded.
- **FastICA:** PCA whitening uses the existing compute execution backend.
  Deflationary fixed-point iterations use tanh and reorthogonalization;
  components have unit population variance and signs are canonicalized,
  but their source order is not identifiable. Components is K×P and Mixing
  is P×K. InverseTransform reconstructs the retained PCA subspace. Requested
  numerically rank-deficient components are rejected; reduce Components.
- **Isolation Forest:** independent seeded subsamples without replacement,
  random varying feature and uniform split, corrected isolation path
  lengths. Defaults: 100 trees, min(256,N) samples/tree, ceil(log2 sample
  size) depth; bounded exact harmonic lookup with asymptotic correction for
  large leaves. Scores lie in [0,1] and larger means more anomalous.
- **LOF:** exact kth-distance neighborhoods include every distance tie.
  TrainingScores excludes self; novel queries include all training samples,
  even an identical row. A positive reach-distance floor prevents infinite
  densities on duplicates. Score around 1 indicates similar local density.
- **Robust covariance:** median/MAD initial support, iterative trimming at
  the smallest squared Mahalanobis distances, ridge covariance. It is
  a deterministic local heuristic, not a global minimum covariance
  determinant solver. A single elliptical inlier population is assumed.

All anomaly Predict methods return 0 for normal and 1 for anomalous. For
positive contamination, the threshold is the empirical (1-contamination)
quantile using the smallest order statistic at or above that percentile;
only strictly larger values are flagged, so ties may reduce the flagged
fraction. Zero contamination chooses the model's default: .5 for isolation
forest, 1.5 for LOF, and 0.1 empirical contamination for robust covariance.

The common weighted covariance helper uses diagonal ridge, symmetric
accumulation and the reusable native
`algo/numeric/linalg/decomposition/host.Cholesky` factor for log determinant
and triangular solves, never an explicit inverse. Persisted GMM and robust
covariance rebuild and validate the positive-definite factors on load.

## Complexity and backend limitations

N = samples, P = features, K = components or neighbors, T = trees,
S = samples per isolation tree, D = tree depth, I = iterations.

| Algorithm | Main training cost | Workspace / fitted state |
| --- | --- | --- |
| DBSCAN | O(N²P) | O(N) scratch, up to O(NP) fitted cores |
| Agglomerative | O(N²P + N² log N) | O(N²) distances and lazy heap; O(N) fitted merges |
| Full GMM | O(I K (NP² + P³)) per restart | O(NK + KP²) plus input |
| NMF | O(I NPK) per restart | O(NP + NK + KP) |
| FastICA | thin SVD plus O(I NK² + IK³) extraction | O(NK + KP + K²) plus whitening |
| Isolation Forest | O(T SPD) typical bounded depth, plus optional training scoring | O(N + TS) |
| LOF | O(N²(P + log N)) | O(NP + N); recomputes neighborhoods in three passes |
| Robust covariance | O(I(NP² + P³ + N log N)) | O(N + P²) plus input |

Exact clustering and LOF are intended for modest sample sizes. No claim
is made that these native implementations outperform approximate or
specialized libraries; the lazy hierarchy heap in particular has substantial
allocation overhead. Full covariance needs ridge scaling appropriate for the
feature units. NMF, ICA, GMM and trimmed covariance are local optimizers.
No GPU-native training is added here; only ICA whitening uses the supplied
compute backend.

## Verification

```sh
go test -count=1 -run '^TestPhase8' ./algo/learning
go test -count=1 ./algo/learning/... ./examples/learning/... ./algo/numeric/linalg/decomposition/host
go test -race -count=1 -run '^TestPhase8' ./algo/learning
go test -run '^$' -bench '^BenchmarkPhase8' -benchtime=100ms -count=3 ./algo/learning
```

Tests include known cluster memberships and dendrogram heights; analytical
full covariance/log density; NMF reconstruction and nonnegative factors;
ICA source recovery up to permutation/sign; duplicate points and injected
outliers; cancellation, invalid parameters, and model round trips.
Raw timing measurements are in [benchmarks/learning/phase8.txt](../../benchmarks/learning/phase8.txt).

Future extensions: minibatch K-Means, K-Medoids, OPTICS/HDBSCAN, spectral
clustering, one-class SVM, approximate neighbor search and manifold
learning. They are not claimed as implemented by Phase 8.
