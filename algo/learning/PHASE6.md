# Phase 6 — Machine learning infrastructure

Native Go host-side infrastructure for the existing classical model families.
This phase preserves existing model APIs and explicit CPU/CUDA execution.
No new dependencies are required.

## Data and model selection

- `data.KFold`: deterministic balanced partitions, optional seeded shuffle.
- `data.StratifiedKFold`: each class represented in every validation fold.
  Requires at least k observations per class.
- `data.GroupKFold`: no group overlaps train/test; balances row counts greedily.
- `data.TimeSeriesSplit`: chronological expanding/rolling windows, test size
  and gap; no future leakage.
- `data.WeightedSample`: seeded weighted sampling with replacement.
- `modelselection.CrossValidate`: fresh model for each fold, returns per-fold
  scores, unweighted mean and population standard deviation.
- `GridSearch`, `RandomSearch`: explicit typed candidates; maximize or minimize
  an objective. Random search samples the supplied finite set without replacement.
  Ties favor the first evaluated candidate. No automatic refit.
- `ParameterGrid`: deterministic Cartesian product with sorted names.
- `LearningCurve`: training and validation scores for nested training prefixes.
  Callers control training-index order.

Fit callbacks should construct independent fitted models. No universal fitted
model type is introduced. Fold evaluation is serial to avoid unexpected
contention between callers' compute executions. Errors include the candidate
and/or fold index. Nonfinite scores are rejected. Search returns completed
candidate results on failure; callers must check the error.

## Preprocessing and features

Robust (median/IQR) and max-absolute scaling; median imputation (NaN only);
empirical uniform quantile transformation (average ranks for ties, linear
interpolation, clipping). Quantile fitting stores one sorted vector per
column. Feature transforms return independent dense matrices.

`feature.FitPolynomial` supports bias and interaction-only options, orders
terms by degree then feature indices, and bounds expansion metadata.
`feature/selection.FitVarianceThreshold` retains features with strictly
greater population variance than the threshold; a zero-column result is
rejected because dense.Matrix requires positive dimensions.

## Pipeline and search example

```go
// x is dense.Matrix[float64]; y is []int.
folds, err := data.StratifiedKFold(y, 3, true, 42)
if err != nil { return err }

fit := func(ctx context.Context, x dense.Matrix[float64], y []int,
    k int) (*pipeline.Model[int, *neighbors.Classifier], error) {
    return pipeline.Fit(ctx, x, y,
        func(ctx context.Context, x dense.Matrix[float64], y []int) (*neighbors.Classifier, error) {
            return neighbors.FitClassifier(ctx, x, y, neighbors.Options{K: k})
        },
        pipeline.Adapt(preprocessing.FitMedianImputer),
        pipeline.Adapt(preprocessing.FitStandardScaler),
    )
}

result, err := modelselection.GridSearch(ctx, x, y, folds,
    []int{1, 3, 5}, fit, metric.Accuracy[int], modelselection.Maximize)
if err != nil { return err }

best, err := fit(ctx, x, y, result.Candidates[result.BestIndex].Parameters)
if err != nil { return err }
predicted, err := best.Predict(x)
if err != nil { return err }
_ = predicted
```

All transforms are refitted inside each fold's call to fit; test rows are
transformed with that fold's fitted state. Numeric feature stages retain the
sample dimension and can change feature width. `Adapt` wraps concrete
transform factories; `Transform` adapts stateless transforms. FitChain can also
be used independently of a predictor.

## Evaluation

- Multiclass confusion matrix (rows actual, columns predicted; sorted labels),
  per-class precision/recall/F1 and macro, micro, support-weighted averages.
  Undefined ratios are zero.
- Multiclass log loss (explicit class-column order, true probabilities clipped
  to 1e-15), precision-recall curve, trapezoidal PR-AUC and step-integral
  average precision. Tied scores are evaluated together.
- Exact Euclidean silhouette, adjusted Rand index.
- Graded NDCG and binary AP@k/MAP@k for pre-ranked relevance lists.
- Host hinge (-1/+1 labels), pinball/quantile and log-cosh losses.
- Binary Platt calibration (smoothed labels, damped Newton steps) and isotonic
  calibration (pooled adjacent violators, interpolation). Fit calibrators on
  held-out scores rather than scores used to train the estimator.
- Held-out permutation importance, independent seeded permutations per
  feature, mean and population standard deviation of score degradation.

## Persistence

Classical fitted models, fitted preprocessing, polynomial/variance features,
text vectorizer and calibrators implement encoding.BinaryMarshaler and
encoding.BinaryUnmarshaler. This is a versioned JSON representation, not
a Go memory dump. It stores fitted state only, validates model type, version,
dimensions, finite data and structural invariants, and is device independent.
Decoding validates a temporary state before assigning to the receiving model.
Load does not train a model or require compute setup.

```go
var buf bytes.Buffer
err := persistence.Save(&buf, best)
if err != nil { return err }

// Restore a pipeline using explicit concrete stage and estimator factories.
restored, err := pipeline.RestoreModel[int](buf.Bytes(),
    func() *neighbors.Classifier { return new(neighbors.Classifier) },
    pipeline.AdaptRestore(func() *preprocessing.MedianImputer { return new(preprocessing.MedianImputer) }),
    pipeline.AdaptRestore(func() *preprocessing.StandardScaler { return new(preprocessing.StandardScaler) }),
)
if err != nil { return err }
_ = restored

// Standalone model restore is typed:
var model neighbors.Classifier
err = persistence.Load(reader, &model, 0) // 0 selects 64 MiB limit
```

Stateless closures or custom stages must implement the codec to be saved;
executable code is never serialized. For untrusted pipeline byte slices,
enforce an input size limit before RestoreModel. Saved KNN/KDE models and
quantile transforms may include individual training feature rows; treat
artifacts as potentially sensitive. Existing NN checkpoints remain separate
and unchanged. Sparse alternatives and accelerated classical algorithms are
future work.

## Tests

```sh
go test -count=1 -run '^TestPhase6' ./algo/learning
go test -count=1 ./algo/learning/... ./examples/learning/...
```
