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
	workers := workerCount(n, limit)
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
		startWorker(&wg, i, run)
	}
	run(0)
	wg.Wait()
	if interrupted.Load() {
		return ctx.Err()
	}
	return nil
}

// workerCount is shared by element-wise and reduction kernels. A limit of
// zero selects the current scheduler capacity.
func workerCount(n, limit int) int {
	if n < 2*minParallelElements || limit == 1 {
		return 1
	}
	workers := runtime.GOMAXPROCS(0)
	if limit > 0 {
		workers = min(workers, limit)
	}
	return max(1, min(workers, n/minParallelElements))
}

// reduceBlocks computes disjoint local states and merges in partition order.
// Scheduling cannot affect the result for a fixed partition configuration.
func reduceBlocks[S any](ctx context.Context, n, limit int, accumulate func(*S, int, int), merge func(*S, S)) (S, error) {
	var zero S
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	workers := workerCount(n, limit)
	if workers == 1 {
		var result S
		if err := blocks(ctx, n, func(lo, hi int) { accumulate(&result, lo, hi) }); err != nil {
			return zero, err
		}
		return result, nil
	}
	// Each worker has an independent state. Publish only once per worker;
	// merge after Wait provides the necessary happens-before relationship.
	partials := make([]S, workers)
	var wg sync.WaitGroup
	var interrupted atomic.Bool
	q, r := n/workers, n%workers
	run := func(i int) {
		lo := i*q + min(i, r)
		hi := (i+1)*q + min(i+1, r)
		var local S
		if err := blocks(ctx, hi-lo, func(a, b int) { accumulate(&local, lo+a, lo+b) }); err != nil {
			interrupted.Store(true)
			return
		}
		partials[i] = local
	}
	for i := 1; i < workers; i++ {
		startWorker(&wg, i, run)
	}
	run(0)
	wg.Wait()
	if interrupted.Load() {
		return zero, ctx.Err()
	}
	result := partials[0]
	for _, p := range partials[1:] {
		merge(&result, p)
	}
	return result, nil
}

// Limit additional workers across concurrent kernels. The calling goroutine
// always makes progress; unavailable slots are executed inline, avoiding
// nested waits and preserving the predetermined reduction partitions.
var extraWorkers atomic.Int64

func startWorker(wg *sync.WaitGroup, i int, run func(int)) {
	for {
		n := extraWorkers.Load()
		if n >= int64(max(0, runtime.GOMAXPROCS(0)-1)) {
			run(i)
			return
		}
		if extraWorkers.CompareAndSwap(n, n+1) {
			break
		}
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer extraWorkers.Add(-1)
		run(i)
	}()
}
