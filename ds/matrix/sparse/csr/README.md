# Compressed sparse row matrix

Matrix[T] owns immutable, canonical row offsets, column indices and numeric
values. Columns in each row are strictly increasing. Explicitly stored
zeros are retained. New validates and copies CSR arrays. FromCSC converts
an immutable CSC pattern plus numerical values to CSR in O(rows+cols+nnz)
time without a dense matrix or sorting. Arrays returns detached copies,
while RowRange, Column, Value and Slot provide indexed read-only access.

Mutation of a coefficient matrix requires constructing a new matrix.
Numerical algorithms are implemented in algo/numeric/linalg; compute-resident
CSR views and device allocations are separate in compute.

`FromDense` omits entries equal to the zero value and `Dense` explicitly
materializes implicit zeros into new contiguous storage. Sparse learners
operate directly on CSR slots without calling `Dense`.
