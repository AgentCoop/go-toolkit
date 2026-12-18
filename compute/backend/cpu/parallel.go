package cpu

import (
	"context"
	"runtime"
	"sync"
	"sync/atomic"
)

// Avoid goroutine startup overhead for small vectors and give each worker
// enough contiguous work to amortize scheduling and synchronization.
const minParallelElements = 32 * 1024

// elementwiseBlocks processes disjoint logical output ranges. On cancellation,
// a subset of ranges may have been modified (not necessarily a prefix). It
// always joins every worker before returning, preserving synchronous execution.
func elementwiseBlocks(ctx context.Context, n, limit int, fn func(lo, hi int)) error {
	if n < 2*minParallelElements || limit == 1 {
		return blocks(ctx, n, fn)
	}
	workers := runtime.GOMAXPROCS(0)
	if limit > 0 {
		workers = min(workers, limit)
	}
	workers = min(workers, n/minParallelElements)
	if workers < 2 {
		return blocks(ctx, n, fn)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// Align partitions to the underlying cancellation chunks.
	chunks := (n-1)/vectorChunk + 1
	q, remainder := chunks/workers, chunks%workers
	var wg sync.WaitGroup
	var interrupted atomic.Bool
	run := func(i int) {
		start := i*q + min(i, remainder)
		end := (i+1)*q + min(i+1, remainder)
		lo, hi := start*vectorChunk, n
		if end < chunks {
			hi = end * vectorChunk
		}
		if err := blocks(ctx, hi-lo, func(a, b int) { fn(lo+a, lo+b) }); err != nil {
			interrupted.Store(true)
		}
	}
	for i := 1; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			run(i)
		}(i)
	}
	run(0)
	wg.Wait()
	if interrupted.Load() {
		return ctx.Err()
	}
	return nil
}
