# Phase 11 — advanced neural networks and transformers

Phase 11 extends the resident compute-backed neural network runtime rather than
creating a separate tensor or optimization implementation.

| Area | Implementation |
| --- | --- |
| Graphs | nn/layer/composition: topological DAG, addition, concatenation, residual connections, independent child binding and state |
| Positions | nn/layer/position: sinusoidal, learned (model), rotary (adjacent pairs), none |
| Attention | nn/layer/attention: generic rectangular dot product, multi-head self-attention, exact causal prefixes with offset |
| Blocks | nn/layer/transformer: pre-norm self-attention, residuals, GELU FFN, dropout, LayerNorm/RMSNorm |
| Models | nn/model: encoder-only and causal decoder-only, token embeddings, final norm, optionally tied output embedding |
| Inference | nn/model: resident per-layer KV cache; nn/generation: greedy, temperature, top-k, nucleus sampling, EOS and seeded generation |
| Training | nn/training: sparse token cross entropy, valid-target-weighted microbatch accumulation, constant/warmup-cosine/step-decay LR, FP64 and mixed FP32/64 |
| Persistence | nn/checkpoint: versioned transformer model and optional optimizer history |

## Shapes and usage

Token IDs are batch-major, with exactly Batch * Tokens entries. Transformer
logits are a flat row-major slice of shape [Batch*Tokens, Vocabulary], and
Encode produces [Batch*Tokens, Features]. Each sequence attends independently.
Encoder attention is bidirectional; decoder attention is causal. The
standalone Block implements the existing Layer contract for input width
Tokens*Features and preserves that width. Its parameters are reusable as
part of a Sequential model or graph.

Example (assuming ctx and an opened compute execution e):

```go
m, err := model.NewDecoder(ctx, e, model.TransformerOptions{
    Vocabulary: 16, MaxTokens: 32, Features: 8,
    Heads: 2, Hidden: 32, Layers: 2,
    Position: position.Rotary, TieEmbeddings: true, Seed: 42,
})
if err != nil { return err }
defer m.Close()
tr, err := training.NewTokenTrainer(ctx, m, training.TokenTrainerOptions{
    Optimizer: stochastic.Config{Kind: stochastic.Adam, LearningRate: .01},
    Precision: training.MixedFloat32,
    LossScale: 128,
    Schedule: training.Schedule{
        Kind: training.WarmupCosine, WarmupSteps: 5, TotalSteps: 100,
    },
})
if err != nil { return err }
defer tr.Close()
batch := training.TokenBatch{
    IDs: []int{1, 2, 3}, Targets: []int{2, 3, 4},
    Batch: 1, Tokens: 3,
}
for i := 0; i < 100; i++ {
    if _, err := tr.Step(ctx, batch); err != nil { return err }
}
tokens, err := generation.Generate(ctx, m, []int{1}, generation.Options{
    MaxNewTokens: 3, Sampling: generation.Sampling{Temperature: 0},
})
```

Required imports use go-toolkit/algo/learning/nn/model,
nn/layer/position, nn/training, nn/generation, and
go-toolkit/algo/optimization/stochastic.

The caller supplies shifted targets for decoder-only next-token training.
Target -1 ignores one loss position (not attention). Accumulation weights each
microbatch by the number of valid targets; changing the microbatch partition
can change seeded dropout masks. The learning-rate schedule depends on the
completed optimizer updates, not microbatches. Mixed precision casts FP64
master weights once per optimizer update to a resident FP32 mirror, computes
FP32 gradients, converts them back to FP64, unscales and accumulates before
one checked optimizer update. Loss scaling is static; no FP16, BF16, dynamic
loss-scale controller, or tensor-core-specific implementation is claimed.

NewKVCache allocates bounded resident K/V storage for one causal sequence.
Decode appends a nonempty chunk and returns only new logits. Reset discards
logical history and reuses the allocation. Parameter Store.Load and trainer
updates change a revision; Decode refuses a nonempty stale cache. Call
Store.MarkUpdated before direct borrowed-view modifications. Caches are
ephemeral, not checkpointed. Model, trainer, tape and cache are not
concurrency-safe; close them before the execution, and close trainers/caches
before the model.

SaveTransformer/LoadTransformer serialize model options, weights and optional
trainer options/moments/step count as a versioned JSON document. The target
must have matching model and trainer configuration; passing nil trainer
restores the model alone. Validation precedes writes; a backend failure is
not transactional. Store revision invalidates stale cache after restore.

## Scope

This is a correctness-first reference implementation using the same CPU/CUDA
compute kernels as prior phases. No encoder-decoder cross-attention model,
padding attention mask, batched KV cache, speculative/beam decoding,
tokenizer, pre-trained weight loader, fused attention or captured execution
graph is claimed. Text tokenization is the caller's responsibility. The
existing Sequential Trainer remains FP64; new accumulation/scheduling/mixed
precision are implemented by TokenTrainer.

## Validation

```sh
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 -v -run '^TestPhase11' ./algo/learning/nn
go test ./algo/learning/... ./algo/optimization/stochastic/...
go test -run '^$' -bench '^BenchmarkPhase11' -benchmem -benchtime=100ms ./algo/learning/nn
```

The tests cover graph branching and reverse gradients, exact RoPE values
and gradients, future-token isolation, batch independence, full and cached
inference for each position mode, cache invalidation/reset/capacity, sparse
token training, target-weighted accumulation, mixed precision, deterministic
checkpoint continuation, sampling and schedules. 
