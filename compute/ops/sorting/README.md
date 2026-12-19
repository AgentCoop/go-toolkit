# Sorting

Stable ascending/descending merge sort and argsort, for Float32, Float64,
Int32, Int64, Uint32 and Uint64. Complex ordering is deliberately omitted.

- Sort writes sorted values to dst; dst may exactly alias src.
- Argsort writes the stable zero-based logical permutation into int64
  indices. The input values remain unchanged.
- Equal values, including signed zeros and multiple NaNs, retain their
  original relative order. NaNs are last in both ascending and descending
  order. Integer comparisons use the native integer precision.
- Both accept a caller-owned disjoint scratch vector of exactly the input
  length: T for Sort, int64 for Argsort. No implicit numerical data
  transfers or device workspace allocation are required.

```go
ops := sorting.Float64()
err := ops.SortAsync(ctx, stream, dst, src, valueScratch, sorting.Ascending)
err = ops.ArgsortAsync(ctx, stream, indices, src, indexScratch, sorting.Descending)
```

CPU uses stable bottom-up merges (O(n log n) work). CUDA uses parallel
rank-based merge passes, with a binary search in the opposite run for
each element. This has O(n log^2 n) work and O(log n) launches, with
O(n) explicit scratch space. It supports non-power-of-two lengths and
signed strides; it is not a tuned radix sort. Sort and Argsort have sync
and async forms, and all buffers must stay live until completion.
CUDA uses numerical PTX (CUDA 12.9+, SM 5.0+).

Sort-by-key with arbitrary payloads, partial sort/top-k, radix sort and
distributed/multi-device sorting are not yet provided.
