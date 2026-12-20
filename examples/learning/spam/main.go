// Command spam demonstrates training and using a local SMS spam classifier.
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"go-toolkit/algo/learning/nn/training"
	"go-toolkit/compute"
	"go-toolkit/compute/backend/cpu"
	"go-toolkit/compute/backend/cuda"
	"go-toolkit/compute/device"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "spam:", err)
		os.Exit(1)
	}
}
func openExecution(ctx context.Context, kind string, ordinal int) (rt *compute.Runtime, e *compute.Execution, err error) {
	if ordinal < 0 {
		return nil, nil, fmt.Errorf("device ordinal must be nonnegative")
	}
	switch kind {
	case "cpu":
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cpu.New()), compute.Options{}.WithKernels(cpu.Kernels()))
	case "cuda":
		rt, err = compute.New(ctx, compute.Options{}.WithBackend(cuda.New()), compute.Options{}.WithKernels(cuda.Kernels()))
	default:
		return nil, nil, fmt.Errorf("unknown backend %q; choose cpu or cuda", kind)
	}
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, rt.Close())
			rt = nil
		}
	}()
	devices, err := rt.Devices(ctx)
	if err != nil {
		return rt, nil, err
	}
	for _, info := range devices {
		if info.ID.Kind == device.Kind(kind) && info.ID.Ordinal == ordinal {
			dev, openErr := rt.Open(ctx, info.ID)
			if openErr != nil {
				return rt, nil, openErr
			}
			e, err = rt.Execution(dev)
			return rt, e, err
		}
	}
	return rt, nil, fmt.Errorf("%s device %d unavailable", kind, ordinal)
}
func usage(w io.Writer) {
	fmt.Fprintln(w, "Usage: spam [demo|train|predict] [flags]")
	fmt.Fprintln(w, "  demo     Train, evaluate and classify example messages (default)")
	fmt.Fprintln(w, "  train    Train, evaluate and save to -model PATH")
	fmt.Fprintln(w, "  predict  Load -model PATH and classify positional messages or stdin lines")
	fmt.Fprintln(w, "Use 'spam <command> -h' for command-specific flags.")
}
func run(ctx context.Context, args []string, in io.Reader, out, errOut io.Writer) (err error) {
	command := "demo"
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		command, args = args[0], args[1:]
	}
	if command == "help" {
		usage(out)
		return nil
	}
	if command != "demo" && command != "train" && command != "predict" {
		usage(errOut)
		return fmt.Errorf("unknown command %q", command)
	}
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	flags.SetOutput(errOut)
	backend := flags.String("backend", "cpu", "compute backend (cpu or cuda)")
	ordinal := flags.Int("device", 0, "device ordinal within backend")
	modelPath := flags.String("model", "", "path to model JSON (required for train/predict)")
	threshold := flags.Float64("threshold", .5, "spam score threshold (0..1, exclusive)")
	var dataPath *string
	var c trainConfig
	if command != "predict" {
		dataPath = flags.String("data", "", "UCI-style TSV file; blank uses bundled synthetic examples")
		flags.IntVar(&c.Features, "features", 1200, "maximum vocabulary size")
		flags.IntVar(&c.MinDF, "min-df", 2, "minimum training-document frequency")
		flags.IntVar(&c.Hidden, "hidden", 16, "hidden neurons (0 = linear logistic model)")
		flags.IntVar(&c.Epochs, "epochs", 25, "training epochs")
		flags.IntVar(&c.Batch, "batch", 0, "minibatch size (0 = automatic)")
		flags.Int64Var(&c.Seed, "seed", 42, "split, initialization and shuffling seed")
		flags.Float64Var(&c.TestFraction, "test-fraction", .2, "held-out fraction per class")
		flags.Float64Var(&c.LearningRate, "lr", .01, "Adam learning rate")
		flags.BoolVar(&c.Bigrams, "bigrams", true, "include adjacent word pairs")
	}
	if err = flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if !(*threshold > 0 && *threshold < 1) {
		return fmt.Errorf("threshold must be in (0,1)")
	}
	if command != "demo" && *modelPath == "" {
		return fmt.Errorf("%s requires -model PATH", command)
	}
	if command != "predict" {
		c.Threshold = *threshold
		if err = c.validate(); err != nil {
			return err
		}
		if flags.NArg() != 0 {
			return fmt.Errorf("unexpected positional arguments")
		}
	}
	rt, e, err := openExecution(ctx, *backend, *ordinal)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, rt.Close()) }()
	fmt.Fprintf(out, "Execution: %s (%s)\n", e.Device().Info().Name, e.Device().Info().ID)
	if command == "predict" {
		m, loadErr := loadModel(ctx, e, *modelPath)
		if loadErr != nil {
			return loadErr
		}
		defer func() { err = errors.Join(err, m.Close()) }()
		docs := flags.Args()
		if len(docs) > 0 {
			return printPredictions(ctx, out, m, docs, *threshold)
		}
		scanner := bufio.NewScanner(in)
		scanner.Buffer(make([]byte, 4096), 256*1024)
		for scanner.Scan() {
			if err = ctx.Err(); err != nil {
				return err
			}
			if strings.TrimSpace(scanner.Text()) != "" {
				if err = printPredictions(ctx, out, m, []string{scanner.Text()}, *threshold); err != nil {
					return err
				}
			}
		}
		return scanner.Err()
	}
	samples, info, err := loadMessages(*dataPath)
	if err != nil {
		return err
	}
	corpus := *dataPath
	if corpus == "" {
		corpus = "bundled synthetic demo (not a real-world benchmark)"
	}
	fmt.Fprintf(out, "Corpus: %s\nRecords: %d; retained: %d; duplicates removed: %d; conflicting rows removed: %d\n", corpus, info.Records, len(samples), info.Duplicates, info.Conflicts)
	m, report, err := fit(ctx, e, samples, c, func(s training.EpochStats) error {
		if s.Epoch == 1 || s.Epoch%5 == 0 || s.Epoch == c.Epochs {
			_, err := fmt.Fprintf(out, "epoch %3d/%d loss=%.6f\n", s.Epoch, c.Epochs, s.Loss)
			return err
		}
		return nil
	})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, m.Close()) }()
	fmt.Fprintf(out, "\nTrain: %d (%d spam); test: %d (%d spam); vocabulary: %d\n", report.Train, report.TrainSpam, report.Test, report.TestSpam, report.Features)
	fmt.Fprintf(out, "Held-out results (threshold %.2f; including all-zero feature rows)\n", *threshold)
	printEvaluation(out, "Naive Bayes (CPU)", report.Baseline)
	printEvaluation(out, "Neural network", report.Network)
	if *modelPath != "" {
		if err = saveModel(ctx, *modelPath, m); err != nil {
			return err
		}
		fmt.Fprintln(out, "Model saved:", *modelPath)
	}
	if command == "demo" {
		fmt.Fprintln(out, "\nNew messages:")
		return printPredictions(ctx, out, m, []string{
			"Are you free for dinner tomorrow evening?",
			"Congratulations! Claim your FREE cash prize now!",
			"Please call me when you arrive at the office.",
			"Limited time offer! Redeem your exclusive gift voucher today.",
			"The meeting is moved to Friday at ten.",
			"blorptastic zygophrax",
		}, *threshold)
	}
	return nil
}
func printEvaluation(w io.Writer, name string, e evaluation) {
	c := e.Confusion
	fmt.Fprintf(w, "%-18s accuracy=%6.2f%% precision=%6.2f%% recall=%6.2f%% F1=%.4f AUC=%.4f\n", name, c.Accuracy()*100, c.Precision()*100, c.Recall()*100, c.F1(), e.AUC)
	fmt.Fprintf(w, "  TN=%d FP=%d FN=%d TP=%d; no known terms=%d; fit=%s\n", c.TN, c.FP, c.FN, c.TP, e.Unrecognized, e.Duration.Round(1e6))
}
func printPredictions(ctx context.Context, w io.Writer, m *classifier, docs []string, threshold float64) error {
	p, err := m.predict(ctx, docs, threshold)
	if err != nil {
		return err
	}
	for i, s := range p {
		if !s.Recognized {
			_, err = fmt.Fprintf(w, "UNKNOWN  (no recognized terms) %q\n", docs[i])
		} else {
			_, err = fmt.Fprintf(w, "%-7s spam score=%6.2f%%  %q\n", strings.ToUpper(s.Label), s.Score*100, docs[i])
		}
		if err != nil {
			return err
		}
	}
	return nil
}
