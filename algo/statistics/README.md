# Streaming statistics

`Moments` is a zero-value usable scalar accumulator retaining a count, mean,
sum of squared deviations (M2), minimum and maximum. `Add` uses Welford
updates and `Merge` uses Chan’s parallel formula; both reject overflowing
or nonfinite results without changing the prior accumulator. `Snapshot`
and `RestoreMoments` allow checkpointing. `PopulationVariance` and
`SampleVariance` use count and count-1 divisors respectively, and return NaN
when insufficient data is available. The accumulator is mutable; synchronize
concurrent use externally.

Online standardization and incremental PCA reuse these moments.
