package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"go-toolkit/algo/learning/bayes"
	"go-toolkit/algo/learning/data"
	"go-toolkit/algo/learning/feature/text"
	"go-toolkit/algo/learning/loss"
	"go-toolkit/algo/learning/metric"
	"go-toolkit/algo/learning/nn/activation"
	"go-toolkit/algo/learning/nn/model"
	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/algo/optimization/stochastic"
	"go-toolkit/compute"
	"go-toolkit/ds/matrix/dense"
)

const maxFeatures = 4096
const maxHidden = 128
const maxCells = 16_000_000

type trainConfig struct {
	Features, MinDF, Hidden, Epochs, Batch int
	Seed                                   int64
	TestFraction, Threshold, LearningRate  float64
	Bigrams                                bool
}

func (c trainConfig) validate() error {
	if c.Features < 1 || c.Features > maxFeatures || c.MinDF < 1 || c.Hidden < 0 || c.Hidden > maxHidden || c.Epochs < 1 || c.Epochs > 10000 || c.Batch < 0 || !(c.TestFraction > 0 && c.TestFraction < 1) || !(c.Threshold > 0 && c.Threshold < 1) || !(c.LearningRate > 0 && c.LearningRate <= 1) {
		return fmt.Errorf("invalid training configuration (features 1..%d, hidden 0..%d, min-df >=1, epochs 1..10000, batch >=0, test fraction and threshold in (0,1), learning rate in (0,1])", maxFeatures, maxHidden)
	}
	return nil
}

type classifier struct {
	features *text.Vectorizer
	net      *model.Sequential
	hidden   int
}

func (m *classifier) Close() error {
	if m == nil || m.net == nil {
		return nil
	}
	return m.net.Close()
}
func makeNetwork(ctx context.Context, e *compute.Execution, features, hidden int, seed int64) (*model.Sequential, error) {
	if features < 1 || features > maxFeatures || hidden < 0 || hidden > maxHidden {
		return nil, fmt.Errorf("invalid model dimensions")
	}
	widths := []int{features, 1}
	if hidden > 0 {
		widths = []int{features, hidden, 1}
	}
	return model.NewMLP(ctx, e, model.MLPOptions{Widths: widths, Hidden: activation.ReLU, Seed: seed})
}

type evaluation struct {
	Confusion    metric.Confusion
	AUC          float64
	Unrecognized int
	Duration     time.Duration
}
type trainingReport struct {
	Train, Test, TrainSpam, TestSpam, Features int
	Baseline, Network                          evaluation
	Epochs                                     int
	FirstLoss, LastLoss                        float64
}

func splitMessages(samples []message, config trainConfig) (train, test []message, err error) {
	labels := make([]int, len(samples))
	var spam int
	for i, s := range samples {
		if s.Label != 0 && s.Label != 1 {
			return nil, nil, fmt.Errorf("invalid label")
		}
		labels[i] = s.Label
		spam += s.Label
	}
	if spam < 2 || len(samples)-spam < 2 {
		return nil, nil, fmt.Errorf("need at least two messages of each class after deduplication")
	}
	a, b, err := data.StratifiedSplit(labels, config.TestFraction, config.Seed)
	if err != nil {
		return nil, nil, err
	}
	train, err = data.Select(samples, a)
	if err != nil {
		return nil, nil, err
	}
	test, err = data.Select(samples, b)
	return train, test, err
}
func unpack(samples []message) ([]string, []int, int) {
	docs := make([]string, len(samples))
	y := make([]int, len(samples))
	spam := 0
	for i, s := range samples {
		docs[i], y[i] = s.Text, s.Label
		spam += s.Label
	}
	return docs, y, spam
}
func evaluate(labels []int, scores []float64, threshold float64, features dense.Matrix[float64]) (evaluation, error) {
	pred := make([]int, len(scores))
	empty := 0
	for i, s := range scores {
		if s >= threshold {
			pred[i] = 1
		}
		if !recognized(features.Row(i)) {
			empty++
		}
	}
	c, err := metric.BinaryConfusion(labels, pred)
	if err != nil {
		return evaluation{}, err
	}
	auc, err := metric.ROCAUC(labels, scores)
	if err != nil {
		return evaluation{}, err
	}
	return evaluation{Confusion: c, AUC: auc, Unrecognized: empty}, nil
}
func recognized(row []float64) bool {
	for _, v := range row {
		if v != 0 {
			return true
		}
	}
	return false
}
func column(m dense.Matrix[float64], j int) []float64 {
	out := make([]float64, m.Rows())
	for i := range out {
		out[i] = m.At(i, j)
	}
	return out
}
func baseline(ctx context.Context, v *text.Vectorizer, trainDocs, testDocs []string, trainY, testY []int, threshold float64) (evaluation, error) {
	x, err := v.Transform(ctx, trainDocs, text.Counts)
	if err != nil {
		return evaluation{}, err
	}
	start := time.Now()
	nb, err := bayes.FitMultinomial(ctx, x, trainY, bayes.CountOptions{Alpha: 1})
	elapsed := time.Since(start)
	if err != nil {
		return evaluation{}, err
	}
	z, err := v.Transform(ctx, testDocs, text.Counts)
	if err != nil {
		return evaluation{}, err
	}
	probs, err := nb.PredictProba(z)
	if err != nil {
		return evaluation{}, err
	}
	ev, err := evaluate(testY, column(probs, 1), threshold, z)
	ev.Duration = elapsed
	return ev, err
}

// fit learns the feature vocabulary exclusively from the training split.
// The held-out test is evaluated once after training, not used to tune weights.
func fit(ctx context.Context, e *compute.Execution, samples []message, c trainConfig, onEpoch func(training.EpochStats) error) (result *classifier, report trainingReport, err error) {
	if err = c.validate(); err != nil {
		return nil, report, err
	}
	train, test, err := splitMessages(samples, c)
	if err != nil {
		return nil, report, err
	}
	trainDocs, trainY, trainSpam := unpack(train)
	testDocs, testY, testSpam := unpack(test)
	v, err := text.Fit(ctx, trainDocs, text.Options{MaxFeatures: c.Features, MinDocumentFrequency: c.MinDF, Bigrams: c.Bigrams})
	if err != nil {
		return nil, report, err
	}
	report.Train, report.Test, report.TrainSpam, report.TestSpam, report.Features = len(train), len(test), trainSpam, testSpam, v.Len()
	if len(samples) > maxCells/v.Len() {
		return nil, report, fmt.Errorf("dense matrix would exceed %d cells; reduce -features or dataset size", maxCells)
	}
	report.Baseline, err = baseline(ctx, v, trainDocs, testDocs, trainY, testY, c.Threshold)
	if err != nil {
		return nil, report, err
	}
	x, err := v.Transform(ctx, trainDocs, text.TFIDF)
	if err != nil {
		return nil, report, err
	}
	targets := make([]float64, len(trainY))
	for i, y := range trainY {
		targets[i] = float64(y)
	}
	y, err := dense.New(len(targets), 1, targets)
	if err != nil {
		return nil, report, err
	}
	net, err := makeNetwork(ctx, e, v.Len(), c.Hidden, c.Seed)
	if err != nil {
		return nil, report, err
	}
	m := &classifier{features: v, net: net, hidden: c.Hidden}
	defer func() {
		if err != nil {
			err = errors.Join(err, m.Close())
			result = nil
		}
	}()
	d, err := training.NewDataset(ctx, e, x, y, loss.BinaryLogits)
	if err != nil {
		return nil, report, err
	}
	defer func() { err = errors.Join(err, d.Close()) }()
	tr, err := training.New(ctx, net, stochastic.Config{Kind: stochastic.Adam, LearningRate: c.LearningRate, WeightDecay: .0001})
	if err != nil {
		return nil, report, err
	}
	defer func() { err = errors.Join(err, tr.Close()) }()
	batch := c.Batch
	if batch == 0 {
		batch = 128
		if len(train) < 500 {
			batch = 16
		}
	}
	start := time.Now()
	hist, err := tr.Fit(ctx, d, training.FitOptions{Epochs: c.Epochs, BatchSize: batch, Shuffle: true, Seed: c.Seed, OnEpoch: onEpoch})
	elapsed := time.Since(start)
	if err != nil {
		return nil, report, err
	}
	report.Epochs = len(hist.Epochs)
	report.FirstLoss = hist.Epochs[0].Loss
	report.LastLoss = hist.Epochs[len(hist.Epochs)-1].Loss
	z, err := v.Transform(ctx, testDocs, text.TFIDF)
	if err != nil {
		return nil, report, err
	}
	probs, err := net.PredictProba(ctx, z, loss.BinaryLogits)
	if err != nil {
		return nil, report, err
	}
	report.Network, err = evaluate(testY, column(probs, 0), c.Threshold, z)
	report.Network.Duration = elapsed
	if err != nil {
		return nil, report, err
	}
	return m, report, nil
}

type prediction struct {
	Label      string
	Score      float64
	Recognized bool
}

func (m *classifier) predict(ctx context.Context, docs []string, threshold float64) ([]prediction, error) {
	if !(threshold > 0 && threshold < 1) {
		return nil, fmt.Errorf("threshold must be in (0,1)")
	}
	if len(docs) > maxCells/m.features.Len() {
		return nil, fmt.Errorf("too many messages")
	}
	x, err := m.features.Transform(ctx, docs, text.TFIDF)
	if err != nil {
		return nil, err
	}
	p, err := m.net.PredictProba(ctx, x, loss.BinaryLogits)
	if err != nil {
		return nil, err
	}
	result := make([]prediction, len(docs))
	for i := range result {
		score := p.At(i, 0)
		known := recognized(x.Row(i))
		label := "ham"
		if score >= threshold {
			label = "spam"
		}
		if !known {
			label = "unknown"
		}
		result[i] = prediction{label, score, known}
	}
	return result, nil
}
