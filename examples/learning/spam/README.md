# SMS spam classification

A runnable, local text-classification demo built entirely on go-toolkit. It
learns from labeled messages, evaluates on a held-out split, then classifies
previously unseen text as HAM (ordinary message), SPAM or UNKNOWN.

## Quick start

From the repository root:

```sh
# No download, no external Go dependencies, no GPU required.
go run ./examples/learning/spam demo -backend cpu

# Same model and training pipeline on a real NVIDIA GPU.
go run ./examples/learning/spam demo -backend cuda
```

The embedded dataset contains 120 original synthetic sample messages. It is
for exercising the pipeline, not measuring real-world detection quality.

## Train on real labeled SMS

The optional [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
contains 5,574 labeled messages. Download it once with Python 3 (standard
library only), then train using either backend:

```sh
python3 examples/learning/spam/fetch_data.py

go run ./examples/learning/spam train -backend cuda \
  -data examples/learning/spam/data/SMSSpamCollection \
  -model examples/learning/spam/data/spam-cuda.json

go run ./examples/learning/spam train -backend cpu \
  -data examples/learning/spam/data/SMSSpamCollection \
  -model examples/learning/spam/data/spam-cpu.json
```

Dataset credit: Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection.
UCI Machine Learning Repository. [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84).
Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original corpus is not redistributed in the repository. Downloaded
messages and generated model files in `data/` are ignored by Git.

A custom dataset can be supplied with `-data`. Each nonempty line must
contain a label (`ham` or `spam`), a literal tab, then the message.
Both classes must contain at least two unique messages. Case/whitespace
normalized duplicates are collapsed before splitting; groups with conflicting
labels are removed. Near-duplicates are not removed.

## Detect new messages with a saved model

A model saved during CUDA training can be loaded on the CPU, and vice versa.
The artifact contains the fitted vocabulary and IDF weights, architecture
and neural-network weights. It contains neither raw training messages nor
optimizer state, so it is for inference, not resuming training.
It may still reveal learned vocabulary; treat externally trained models as data.

```sh
go run ./examples/learning/spam predict -backend cpu \
  -model examples/learning/spam/data/spam-cuda.json \
  "Congratulations! Claim your FREE cash prize now!" \
  "Can we meet for lunch tomorrow?" \
  "blorptastic zygophrax"

# Read one message per line from stdin.
printf '%s\n' 'Please call me when you arrive.' 'Claim your free reward!' | \
  go run ./examples/learning/spam predict -backend cpu \
    -model examples/learning/spam/data/spam-cuda.json
```

The default spam decision threshold is 0.5. Pass `-threshold 0.8` to
classify fewer messages as spam. The score is a sigmoid model output, not a
calibrated probability. If none of the terms are in the learned vocabulary,
prediction returns UNKNOWN rather than making a low-information decision.
The saved model file must not already exist when training.

## Architecture

```mermaid
flowchart TD
    Raw[Labeled messages] --> Dedup[Deduplicate]
    Dedup --> Split[Stratified train/test split]
    Split --> Train[Training messages]
    Split --> Test[Held-out messages]
    Train --> Vocab[Fit vocabulary and IDF on training only]
    Vocab --> Counts[Word and bigram counts]
    Vocab --> TFIDF[L2-normalized TF-IDF]
    Counts --> NB[Multinomial Naive Bayes]
    TFIDF --> NN[Dense neural network]
    NN --> Compute[compute.Execution]
    Compute --> CPU[Go CPU]
    Compute --> CUDA[NVIDIA CUDA]
    NB --> Metrics[Held-out metrics]
    NN --> Metrics
    Test --> Metrics
    NN --> Save[JSON checkpoint and vocabulary]
    Vocab --> Save
    Save --> Inference[New message inference]
```

| Stage | Package |
| --- | --- |
| Stratified split | `algo/learning/data` |
| Unicode tokenization and TF-IDF | `algo/learning/feature/text` |
| Multinomial Naive Bayes baseline | `algo/learning/bayes` |
| MLP and mini-batch training | `algo/learning/nn/model`, `nn/training` |
| BCE with logits | `algo/learning/loss` |
| Adam optimizer | `algo/optimization/stochastic` |
| Resident CPU/CUDA operations | `compute` |
| Confusion matrix, F1 and ROC-AUC | `algo/learning/metric` |
| Portable parameter snapshots | `algo/learning/nn/checkpoint` |

The default MLP is a dense vocabulary-size input, 16 ReLU hidden units, and
one logit. Training uses binary cross-entropy with logits and Adam. Inference
applies a sigmoid. The same training implementation runs on CPU and CUDA;
the training dataset resides on the selected device. Tokenization, splitting
and the Naive Bayes baseline run on the host. No silent backend fallback.

## Configuration and evaluation

```sh
go run ./examples/learning/spam train -h
go run ./examples/learning/spam predict -h
```

| Option | Default | Meaning |
| --- | --- | --- |
| `-backend` | cpu | cpu or cuda |
| `-device` | 0 | Backend device ordinal |
| `-features` | 1200 | Maximum vocabulary size |
| `-min-df` | 2 | Minimum training-document frequency |
| `-bigrams` | true | Include adjacent token pairs |
| `-hidden` | 16 | Hidden units; 0 trains a linear logistic model |
| `-epochs` | 25 | Mini-batch training epochs |
| `-batch` | 0 | Automatic: 16 for small training sets, otherwise 128 |
| `-lr` | 0.01 | Adam learning rate |
| `-seed` | 42 | Split, initialization and shuffling seed |
| `-test-fraction` | 0.2 | Held-out fraction per label |
| `-threshold` | 0.5 | Spam decision threshold |

Both classifiers use identical train/test messages and a vocabulary fitted
only on the training partition. Naive Bayes uses raw term counts; the neural
network uses TF-IDF. The report includes accuracy, spam precision, spam
recall, F1, ROC-AUC, and true/false positives and negatives. For evaluation,
all-zero rows receive the model's ordinary threshold decision and their count
is reported; interactive prediction instead abstains on those rows.
A majority-class predictor can look accurate on an imbalanced corpus, so
compare precision, recall and F1 rather than accuracy alone.

Printed fit duration measures only each classifier's fitting loop, excluding
tokenization, device setup, initial dataset upload and held-out prediction.
Neural training times are not isolated GEMM benchmarks. Compare CPU and
CUDA with identical options and repeat runs on an otherwise idle machine.
Naive Bayes is a different algorithm, not another backend for the MLP.

### Measured real-corpus run

AMD Ryzen 7 8700F (8 cores, 16 logical CPUs) and NVIDIA Quadro P2000
(5 GiB, driver 580.196.11), with the default settings above. The downloaded
corpus contained 5,574 rows; removing 415 duplicates left 5,159 messages.
The split contains 4,126 training messages (513 spam) and 1,033 test
messages (129 spam). There were four test messages with no vocabulary terms.

| Method | Accuracy | Spam precision | Spam recall | F1 | ROC-AUC | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multinomial NB (Go CPU) | 98.06% | 89.78% | 95.35% | 0.9248 | 0.9870 | 12 ms |
| MLP (Go CPU) | 98.55% | 96.72% | 91.47% | 0.9402 | 0.9959 | 6.351 s |
| MLP (CUDA) | 98.55% | 96.72% | 91.47% | 0.9402 | 0.9959 | 71.496 s |

Both MLP runs had 900 true negatives, 4 false positives, 11 false negatives
and 118 true positives, and the same displayed epoch losses. The MLP fit
is about 11.3 times faster on CPU for this configuration. These are single
observed runs, not controlled throughput benchmarks; a short integration
test also ran during the CUDA fit. The small MLP, repeated kernel launches,
and float64 operations on an older GPU are plausible contributors; profiling
is required to quantify the bottlenecks. The faster NB is a useful baseline
with a different precision/recall trade-off.

This is a deliberately small, dense, float64 model, not a production spam
filter. Bigrams preserve only local word order, and historical SMS messages
may differ considerably from modern spam. The held-out test is a static
evaluation, not a validation set for tuning. Use a separate validation set
to select a threshold or model hyperparameters in production.

## Tests

```sh
go test ./algo/learning/feature/text ./algo/learning/data ./examples/learning/spam
CUDA_REQUIRE_GPU=1 CUDA_REQUIRE_NUMERICAL_PTX=1 \
  go test -count=1 ./examples/learning/spam
```

Tests exercise preprocessing and artifact validation, training and inference
on CPU, plus checkpoint portability and training on CUDA when available.
The integration tests use only the embedded corpus and do not require a
network connection. Strict CUDA mode fails if the GPU cannot be opened.
