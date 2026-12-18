package cpu

import (
	"context"
	"errors"
	"testing"
)

func TestChunkCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	processed := 0
	err := blocks(ctx, 2*vectorChunk, func(lo, hi int) {
		processed += hi - lo
		cancel()
	})
	if !errors.Is(err, context.Canceled) || processed != vectorChunk {
		t.Fatalf("processed %d, error %v", processed, err)
	}
	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	err = blocks(ctx, 1, func(lo, hi int) { cancel() })
	if err != nil {
		t.Fatalf("operation finished its only chunk: %v", err)
	}
}

func TestParallelBlocksCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	const n = 8*minParallelElements + 1
	visited := make([]bool, n)
	err := elementwiseBlocks(ctx, n, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			visited[i] = true
		}
		cancel()
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("parallel cancellation: %v", err)
	}
	count := 0
	for _, v := range visited {
		if v {
			count++
		}
	}
	if count == 0 || count == n {
		t.Fatalf("unexpected number of processed elements: %d", count)
	}
}
