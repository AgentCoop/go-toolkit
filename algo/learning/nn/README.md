# Neural networks

Reserved package structure for trainable models assembled from reusable layers.
No neural network implementation or public API is provided yet. Phase 3
provides the scalar and resident matrix automatic differentiation tape and
stateful optimizers needed by Phase 4.

| Package | Planned responsibility |
| --- | --- |
| `parameter` | Trainable values, gradients and their explicit storage ownership |
| `model` | Model and layer composition, forward evaluation |
| `layer/linear` | Dense affine layers |
| `layer/convolution` | 1D, 2D and 3D convolutional layers |
| `layer/pooling` | Max and average pooling |
| `layer/normalization` | BatchNorm, LayerNorm and RMSNorm |
| `layer/embedding` | Trainable lookup embeddings |
| `layer/recurrent` | RNN, LSTM and GRU cells |
| `layer/attention` | Scaled dot-product and multi-head attention |
| `layer/dropout` | Seeded dropout with training and inference behavior |
| `activation` | Activation functions and their derivatives |
| `initialization` | Parameter initialization strategies |
| `training` | Training loops, gradient handling and evaluation |
| `checkpoint` | Versioned parameter and training-state persistence |

Use the common [loss](../loss) and [metric](../metric) components, general
[optimizers](../../optimization/README.md), and
[automatic differentiation](../../numeric/differentiation/autodiff/README.md).
Layers may record differentiable work with the resident reverse tape;
training can pass its resident gradient views directly to the optimizer.
Layers should express numerical work using typed compute operations and views
rather than the dispatcher or backend-specific functions. Composed models
can reuse layers instead of creating parallel implementations for each
architecture.

The initial goal is a small multilayer perceptron with testable forward and
backward behavior. Add convolution, recurrence and attention only as the
necessary numerical operations and derivative rules become available.
