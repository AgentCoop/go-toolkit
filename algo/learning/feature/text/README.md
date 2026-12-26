# Text features

Deterministic document feature extraction for classification, search and
other numeric algorithms. Unicode text is lowercased and tokenized into
letters, marks and numbers; standalone numeric tokens and URLs are mapped to
special tokens. Optional adjacent bigrams supplement unigrams.

```go
v, err := text.Fit(ctx, trainingDocuments, text.Options{
    MaxFeatures: 1200, MinDocumentFrequency: 2, Bigrams: true,
})
if err != nil { return err }
x, err := v.Transform(ctx, trainingDocuments, text.TFIDF)
if err != nil { return err }
z, err := v.Transform(ctx, newDocuments, text.TFIDF)
if err != nil { return err }
// x and z are dense.Matrix[float64] with the same feature columns.
```

Features are selected by descending training-document frequency, with
lexical tie-breaking. `Counts` uses raw occurrence counts.
`TFIDF` multiplies counts by `log((1+N)/(1+df))+1`, then L2-normalizes
each nonzero document row. Unrecognized terms are ignored, including
documents whose entire row is zero. No vocabulary changes during inference.
Call `Snapshot` and `Restore` to persist and reconstruct the exact feature
column mapping and IDF weights; snapshots own their data.

A vectorizer is immutable after fitting. Concurrent transforms and snapshots
are safe. CPU preprocessing returns dense host matrices, so very large
vocabularies and corpora require appropriate memory limits. The package does
not train classifiers; see the [SMS spam demo](../../../../examples/learning/spam/README.md)
for training, evaluation and portable model inference.

## Sparse transformation

`TransformSparse(ctx, documents, mode)` emits canonical CSR counts or TF-IDF
with the identical fitted vocabulary and normalization as `Transform`,
without allocating the dense documents-by-vocabulary matrix. Use it with
the incremental classifiers in [Phase 9](../../PHASE9.md).
