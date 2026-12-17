# Slice utilities

Extracted and redesigned from mesh-master's pkg/lang/slice at
f135efe4860451182231911c04a1e1df3485f240. Original tests are retained with
updated imports. No dependency on mesh-master or its reflection package.

Use Go's standard slices package for sorting, searching, cloning, reversing,
compacting, inserting/deleting in place, and chunk iteration. This package
adds transformations and collection operations, checked conversion, and
literal-delimited parsing.

## Operations

- Copying edits: InsertBefore, InsertAfter, Prepend.
- In-place edits: Move (final index), MoveElementAfterIndex (original
  target element), RemoveSwap (unordered O(1) removal), FilterInPlace.
- Transformations: Map, MapErr, FlatMap, Filter, Reduce, Partition, ToAny.
- Queries: Find, Any, All, Count, Contains (compatibility helper).
- Collections: Unique, UniqueBy, GroupBy, IndexBy, Union, Intersection,
  Difference. Distinct elements preserve first-occurrence order;
  IndexBy uses last-value-wins. GroupBy preserves input order inside each
  group, but Go map iteration order is unspecified.
- Gather (checked indexed extraction, repeats allowed), Zip (shortest
  input), IsZero, RandomByteSlice.
- Convert: checked conversion with indexed errors. Supports assignment,
  interfaces and nilable types, decimal number and boolean string parsing,
  string formatting and real numeric conversions. Integer conversions
  reject truncation, non-finite values and overflow; floating-point rounding
  is permitted. Not a lossless numeric or general reflection framework.
- Parser: concrete type, typed construction options (split limit, whitespace
  trimming, skip empty), detached Values, Map and Filter, Original and Join.

Returned slices are shallow copies unless explicitly in place. Elements
that reference other objects continue to share those objects. Predicate
and mapping callbacks run synchronously. MapErr and Convert return no
partial result on error. Comparable keys use Go equality (including the
usual non-reflexive NaN behavior).

## Migration differences

Convert and RandomByteSlice now return (value, error) instead of silently
returning nil or discarding errors. Prefer Map for statically typed
conversion and MapErr for custom checked conversions. Parser.String returns
current joined values; Original returns the initial unmodified input.
Parser options are typed and WithSplitN(0) follows strings.SplitN (zero
parts); the default remains unlimited splitting. Add appends verbatim.
InsertAfter retains the original append behavior for negative/out-of-range
indices but always returns independent storage. MoveElementAfterIndex
performs stable relocation, not a swap. Parser does not support quoting,
escaping or CSV semantics.

Example:

```go
parts := slice.NewParser(" 1, 2, , 3 ", ",",
    slice.ParserOptions{}.WithTrimSpace(),
    slice.ParserOptions{}.WithSkipEmpty(),
)
values, err := slice.Convert[string, int](parts.Values())
// Check err before using values.
```
