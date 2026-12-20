package main

import (
	"bytes"
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseMessages(t *testing.T) {
	samples, stats, err := parseMessages(strings.NewReader("ham\tHello world\nHAM\t hello   WORLD \nspam\tWin cash\nspam\tOther message\nham\tOTHER MESSAGE\n"))
	if err != nil {
		t.Fatal(err)
	}
	if stats.Records != 5 || stats.Duplicates != 1 || stats.Conflicts != 2 || len(samples) != 2 || samples[0].Label != 0 || samples[1].Label != 1 {
		t.Fatalf("samples=%+v stats=%+v", samples, stats)
	}
	for _, bad := range []string{"unknown\tword", "ham", "spam\t ", "\n"} {
		if _, _, err = parseMessages(strings.NewReader(bad)); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}

func TestTrainingAndPortableModel(t *testing.T) {
	ctx := context.Background()
	rt, e, err := openExecution(ctx, "cpu", 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := rt.Close(); err != nil {
			t.Error(err)
		}
	}()
	samples, _, err := loadMessages("")
	if err != nil {
		t.Fatal(err)
	}
	config := trainConfig{Features: 1200, MinDF: 2, Hidden: 16, Epochs: 25, Seed: 42, TestFraction: .2, Threshold: .5, LearningRate: .01, Bigrams: true}
	m, report, err := fit(ctx, e, samples, config, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	}()
	if report.Train+report.Test != len(samples) || report.TrainSpam != 48 || report.TestSpam != 12 || report.Epochs != config.Epochs || report.LastLoss >= report.FirstLoss {
		t.Fatalf("unexpected report: %+v", report)
	}
	for _, r := range []evaluation{report.Baseline, report.Network} {
		c := r.Confusion
		if c.TN+c.TP+c.FN+c.FP != report.Test || c.F1() < .8 || r.AUC < .8 {
			t.Fatalf("unexpected evaluation: %+v", r)
		}
	}
	messages := []string{"Congratulations! Claim your FREE cash prize now!", "Please call me when you arrive at the office.", "blorptastic zygophrax"}
	preds, err := m.predict(ctx, messages, .5)
	if err != nil {
		t.Fatal(err)
	}
	if preds[0].Label != "spam" || preds[1].Label != "ham" || preds[2].Label != "unknown" || preds[2].Recognized {
		t.Fatal(preds)
	}
	path := filepath.Join(t.TempDir(), "model.json")
	if err := saveModel(ctx, path, m); err != nil {
		t.Fatal(err)
	}
	if err := saveModel(ctx, path, m); !errors.Is(err, os.ErrExist) {
		t.Fatalf("overwrite: %v", err)
	}
	check := func(t *testing.T, backend string) {
		t.Helper()
		runtime, execution, err := openExecution(ctx, backend, 0)
		if err != nil {
			if backend == "cuda" && os.Getenv("CUDA_REQUIRE_GPU") != "1" {
				t.Skipf("CUDA unavailable: %v", err)
			}
			t.Fatal(err)
		}
		defer func() {
			if err := runtime.Close(); err != nil {
				t.Error(err)
			}
		}()
		restored, err := loadModel(ctx, execution, path)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := restored.Close(); err != nil {
				t.Error(err)
			}
		}()
		got, err := restored.predict(ctx, messages, .5)
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range preds {
			if got[i].Label != p.Label || got[i].Recognized != p.Recognized || math.Abs(got[i].Score-p.Score) > 1e-8 {
				t.Fatalf("prediction %d: want %+v, got %+v", i, p, got[i])
			}
		}
		// Exercise actual training, not only inference, on the selected backend.
		trained, r, err := fit(ctx, execution, samples, config, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := trained.Close(); err != nil {
				t.Error(err)
			}
		}()
		if r.Network.Confusion.F1() < .8 || r.LastLoss >= r.FirstLoss {
			t.Fatalf("unexpected backend training: %+v", r)
		}
	}
	t.Run("CPU", func(t *testing.T) { check(t, "cpu") })
	t.Run("CUDA", func(t *testing.T) { check(t, "cuda") })
	var out, stderr bytes.Buffer
	if err := run(ctx, []string{"predict", "-model", path}, strings.NewReader(strings.Join(messages, "\n")), &out, &stderr); err != nil {
		t.Fatal(err, stderr.String())
	}
	for _, label := range []string{"SPAM ", "HAM ", "UNKNOWN "} {
		if !strings.Contains(out.String(), label) {
			t.Fatal(out.String())
		}
	}
	bad := filepath.Join(t.TempDir(), "invalid.json")
	if err := os.WriteFile(bad, []byte(`{"version":99}`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModel(ctx, e, bad); err == nil {
		t.Fatal("accepted invalid model")
	}
}
