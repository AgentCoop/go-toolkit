# Neural networks

Phase 4 implements dense neural-network fundamentals: trainable named
parameters, deterministic initializers, affine layers, activation layers,
sequential models and multilayer perceptrons, resident training, and
versioned model/optimizer checkpoints. All numerical work uses the
caller-selected compute CPU or CUDA execution. No backend fallback.
Phase 5 extends the same model/trainer with spatial, sequence and attention
layers, stateful normalization, dropout, tensor transforms and reusable tapes.

| Package | Status |
| --- | --- |
| `parameter` | Flat resident allocation, named matrix views, snapshots |
| `initialization` | Zeros, ones, constants, uniform/normal, Xavier, He, LeCun |
| `layer/linear` | Dense affine layer, optional bias |
| `activation` | Identity, ReLU, sigmoid, tanh, softplus, SiLU, softmax, log-softmax |
| `model` | Sequential composition, MLP factory, logits, prediction/probabilities/classes |
| `training` | Resident data, deterministic mini-batches, loss, optimizer, evaluation, early stopping |
| `checkpoint` | Versioned JSON parameters, running layer state, seed and optional optimizer history |
| `layer/convolution` | Conv1D/Conv2D, stride, symmetric zero padding, dilation, shared weights |
| `layer/pooling` | Max and average 1D/2D pooling |
| `layer/normalization` | LayerNorm, RMSNorm, BatchNorm with resident running state |
| `layer/embedding` | Differentiable table lookup with host integer IDs |
| `layer/recurrent` | Tanh RNN, reset-after GRU, LSTM, full BPTT |
| `layer/attention` | Scaled dot-product and multi-head self-attention, optional exact causal masking |
| `layer/dropout` | Seeded inverted dropout; identity at inference |
| `layer` | Shared layer contract and per-model runtime-state factory |

## Architecture

```mermaid
flowchart TD
    D[Resident dataset] --> B[Batch selection]
    B --> F[Sequential model]
    P[Named parameter views] --> F
    F --> L[Differentiable objective]
    L --> A[Reverse autodiff tape]
    A --> G[Flat resident gradients]
    G --> O[Stochastic optimizer]
    O --> P
    F --> C[Typed compute operations]
    A --> C
    O --> C
    C --> CPU[Compute CPU]
    C --> GPU[CUDA]
    F --> R[Running normalization state]
    R --> S[Checkpoint]
    P --> S
    O --> S
```

A model owns a contiguous parameter store. The layer plan assigns each
weight or bias a stable name, shape and offset; the trainer uses one flat
gradient vector and one optimizer instance for the full allocation.
This avoids per-layer optimizer state counters and partial model updates
between successful optimizer commits. Dataset, model, trainer and tape
own separate resources. None owns the caller's compute runtime.

The `model.Layer` interface is a narrow consumer contract: `Plan` returns the
output width and parameter specifications; `Forward` composes typed
autodiff operations with those parameter tensors. Layers must preserve the
sample dimension. Specifications are immutable; a `layer.Factory` binds a
model-owned runtime instance when nontrainable state is needed. BatchNorm
uses this contract rather than sharing mutable running statistics across models.

For an input batch X with B rows and I features, a dense layer with O
outputs computes Y = XW + b, where W has shape I-by-O and b is a 1-by-O
row bias. The output is B-by-O. Backward propagation is supplied by the
[resident differentiation tape](../../numeric/differentiation/autodiff/README.md);
optimizers are reused from [algo/optimization](../../optimization/README.md).

## Build a model

Choose a compute execution explicitly (CPU or CUDA). See
[compute runtime](../../../compute/README.md) for runtime/device setup.
An MLP's widths include input and output:

```go
m, err := model.NewMLP(ctx, exec, model.MLPOptions{
    Widths: []int{2, 8, 1},
    Hidden: activation.Tanh,
    Seed: 9,
})
if err != nil { return err }
defer m.Close()
```

The example has 33 parameters: 2*8 + 8 + 8*1 + 1. Hidden and output
activation zero-values mean Identity; the default output is raw logits
or regression predictions. ReLU layers default to He uniform initial
weights; other layers default to Xavier uniform. Biases default to zero.
`WeightInit` can override all weights; `linear.Options` permits per-layer
weight/bias initializers and omission of bias.

Alternatively compose explicit layers:

```go
m, err := model.NewSequential(ctx, exec, 2, 9,
    linear.New(8, linear.Options{WeightInit: initialization.HeNormal}),
    activation.New(activation.ReLU),
    linear.New(1, linear.Options{}),
)
```

## Train and evaluate

```go
// XOR inputs and labels, row-major.
x, err := dense.New(4, 2, []float64{0, 0, 0, 1, 1, 0, 1, 1})
if err != nil { return err }
y, err := dense.New(4, 1, []float64{0, 1, 1, 0})
if err != nil { return err }

d, err := training.NewDataset(ctx, exec, x, y, loss.BinaryLogits)
if err != nil { return err }
defer d.Close()

trainer, err := training.New(ctx, m, stochastic.Config{
    Kind: stochastic.Adam, LearningRate: 0.05,
})
if err != nil { return err }
defer trainer.Close()

history, err := trainer.Fit(ctx, d, training.FitOptions{
    Epochs: 250,
    BatchSize: 4,
    StopLoss: 0.025,
})
if err != nil { return err }
predictions, err := m.PredictClasses(ctx, x, loss.BinaryLogits)
if err != nil { return err }
// predictions: [0, 1, 1, 0]
```

Keep the model's output activation Identity when training with a logits
objective. `Predict` returns raw output; `PredictProba` explicitly applies
sigmoid or row-wise softmax for models trained with logit-based objectives
on the selected compute device. `PredictClasses` uses threshold zero for a
single binary logit or row argmax for categorical classification. Softmax
and log-softmax layers are also available for custom compositions.

### Objectives and shapes

| Objective (`loss.Kind`) | Targets | Reduction |
| --- | --- | --- |
| SquaredError | Finite B-by-O | Mean squared error over all elements |
| AbsoluteError | Finite B-by-O | Mean absolute error; subgradient 0 at equality |
| BinaryLogits | Exact 0/1, B-by-O | Mean BCE over all logits |
| CategoricalLogits | B-by-C, C >= 2, each row a nonnegative distribution summing to one | Mean cross-entropy over rows |

BCE uses a stable softplus expression; categorical cross-entropy uses
max-shifted log-softmax. Datasets validate host inputs and targets before
upload. `loss.Kind.Evaluate` is the independent host reference.

### Execution and ownership

- `NewDataset` copies features and targets once to the selected device.
  Nonshuffled batches borrow contiguous slices. Shuffled batches gather
  resident features and targets using uploaded integer indices; indexed
  gathering requires flattened lengths within int32 range.
- `Trainer.Step` performs one full-batch update. `Fit` supports seeded
  mini-batches and keeps a final short batch. Zero batch size means all rows.
  Full-batch shuffling is omitted. Each Fit uses Seed+local epoch index;
  for identical continuation of shuffled training, the caller must retain
  and advance that seed/epoch position.
- Forward resets the trainer-owned ordered reverse tape for each batch,
  retaining its stream, scratch, high-water numerical allocations and a
  bounded cache of static index plans. Backward
  accumulates gradients, which are copied directly into the resident flat
  buffer. The optimizer updates all parameters in one validated step.
  Only scalar loss and finite status flags are downloaded per update.
- Epoch training loss is the row-weighted average of the losses measured
  before each batch update. Optional validation loss is evaluated after
  the epoch without updating parameters. `StopLoss` stops at an epoch
  boundary using validation loss if present. `Evaluate` explicitly
  measures the current model. `OnEpoch` observes completed epochs.
- Fit returns completed epochs on failure; earlier committed updates
  remain. Cancellation is cooperative. A backend commit failure may
  partially modify parameters and invalidate the optimizer.
- Model/Trainer are not safe for concurrent update, prediction or Close.
  Parameter views are borrowed; do not mutate them while a tape uses them.
  Close Trainer, datasets and model before closing their device/runtime.
  A model with no trainable parameters can predict but cannot create a
  Trainer.

## Checkpoints

```go
// Write to a caller-owned io.Writer.
err := checkpoint.Save(ctx, writer, m, trainer)

// Recreate the same model layout and canonical optimizer configuration,
// then load from a caller-owned io.Reader.
err = checkpoint.Load(ctx, reader, restoredModel, restoredTrainer)
```

The versioned JSON snapshot contains input/output widths, named parameter
layout, float64 values, the training RNG seed, nontrainable layer state,
and optional canonical optimizer configuration,
step counter and moment vectors. Version 2 saves running normalization statistics
and the base dropout seed. Version 1 stateless checkpoints remain loadable. A nil trainer saves/loads model parameters and running state only
(or loads weights from a full snapshot). Layout, configuration and numerical
state are checked before mutation. The caller must recreate the same
nonparameterized layers/architecture and data/shuffle state; a checkpoint
does not serialize executable code or automatically reconstruct the model. Dropout
continuation uses the saved model seed and optimizer step; shuffled data
continuation still requires the caller to advance the shuffle epoch/seed.
Validation failure leaves the existing state unchanged; a subsequent
backend write failure is not a transactional rollback. Use a bounded reader
for untrusted files.

## Tests and benchmarks

```sh
go test ./algo/learning/nn/...
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 -v -run '^TestPhase4Backends$' ./algo/learning/nn
python3 scripts/test.py benchmark --package ./algo/learning/nn --bench '^BenchmarkPhase4TrainStep$' --benchtime 100ms --bench-count 3
```

Tests include deterministic initialization, analytic losses and gradients,
stable softmax at extreme equal logits, model layout, shuffled regression,
XOR learning, multiclass classification and checkpoint continuation on
compute CPU and real CUDA. See the [benchmark report](../../../benchmarks/learning/README.md).

## Phase 5 model examples

### Convolutional classifier

The model boundary is still a row-major batch matrix: image samples are
flattened NHWC (height, width, channels), 1D samples NLC. Every layer
declares its logical input shape; the sequential model checks feature widths.

```go
conv := convolution.New2D(
    convolution.Image{Height: 8, Width: 8, Channels: 1},
    convolution.Options{
        Window: convolution.Window{Height: 3, Width: 3},
        OutChannels: 8,
    },
)
pool := pooling.New2D(
    pooling.Image{Height: 6, Width: 6, Channels: 8},
    pooling.Window{
        Height: 2, Width: 2, StrideHeight: 2, StrideWidth: 2,
    },
    pooling.Max,
)
m, err := model.NewSequential(ctx, exec, 64, 7,
    conv,
    activation.New(activation.ReLU),
    pool,
    dropout.New(0.1),
    linear.New(4, linear.Options{}),
)
```

The feature widths are 64 → 288 → 72 → 4. Train with the same Dataset,
Trainer and logits or regression objective as the MLP. Convolution uses
cross-correlation (unflipped filters) and patch matrix × weight matrix.
The reverse mapping is an ordered compressed-row adjacency, avoiding
atomic gradient scatter. Max pooling uses the first tied element and
requires unpadded windows. Average pooling includes zero padding in the
denominator.

### Sequence models

```go
// 12 time steps with 4 features each; keep one final hidden state.
m, err := model.NewSequential(ctx, exec, 12*4, 7,
    recurrent.New(recurrent.LSTM, recurrent.Options{
        Steps: 12, InputSize: 4, HiddenSize: 16,
    }),
    linear.New(2, linear.Options{}),
)
```

Use RNN/GRU/LSTM with fixed-length flattened sequences, zero initial state
per sample and full backpropagation through time. ReturnSequences preserves
all time steps as a flattened row. Carrying recurrent state between batches,
variable-length packed sequences and truncated BPTT are not implemented.

### Self-attention

```go
m, err := model.NewSequential(ctx, exec, 16*32, 7,
    attention.New(attention.Options{
        Tokens: 16, Features: 32, Heads: 4, Causal: true,
    }),
)
```

The multi-head implementation learns combined Q/K/V and output projections.
Causal attention evaluates allowed prefixes exactly rather than masking
with finite sentinels. It preserves the flattened sequence shape.
Embedding.Lookup accepts integer host token metadata and accumulates
repeated-token gradients; it is not a float-feature Sequential layer.

### Normalization and regularization

LayerNorm normalizes a sample's feature row (or each trailing group when
Options.Features is set for token/channel features); RMSNorm uses mean square
without centering and learns only a scale by default. BatchNorm uses
feature-wise batch population statistics (across samples and optional trailing
feature groups) and independent resident running
mean/variance for inference. Its momentum is the weight of the latest
minibatch (default 0.1). Running updates are staged on the tape and
committed after successful finite backward validation; forward-only
training can call CommitState explicitly. The optimizer update occurs
after backward, so a later device/optimizer error is not transactional.
Dropout masks use the model seed and optimizer step; inference is identity.
Stochastic.Config.WeightDecay already provides decoupled weight decay.

## Precision, storage and scope

The shared accelerated tape now supports Float32 (NewFloat32) and Float64
(New), including arbitrary-rank Array metadata, reshape, permutation,
broadcast arithmetic, axis reduction and broadcasted batched GEMM.
The high-level Sequential/Trainer/parameter store and optimizer pipeline
remain Float64. Transformer TokenTrainer adds optional mixed FP32/FP64
forward/backward, static loss scaling, and FP64 master optimization. Tensor
Core paths, FP16/BF16 and dynamic loss scaling are not implemented.

The tape resets the dependency DAG each step; it does not replay a compiled
or captured CUDA graph. Numeric buffers are reused by size until Close;
transient index data is released at Reset. The static index cache retains
at most approximately 32 MiB of index metadata per tape. Repeated distinct
shapes may increase the numerical allocation high-water mark. Specialized
direct convolution, fused recurrent gates and FlashAttention are future
optimization work; current kernels compose the existing compute primitives.

Strict backend tests cover analytic spatial/attention results, finite
differences through every recurrent cell and both attention modes,
Float32/64 tensor kernels, safe index semantics, deterministic dropout,
checkpoint continuation and an end-to-end CNN. See
[Phase 5 benchmarks](../../../benchmarks/learning/README.md).

## Phase 11: composition and transformers

See [Phase 11](../PHASE11.md) for graph composition, transformer blocks,
encoder/decoder-only models, resident KV caching, generation, mixed-precision
token training, accumulation, schedules and versioned checkpoints.
