// Reference numerical kernels. Generated PTX is embedded, with no toolkit
// required at runtime. All entries use the existing vector launch ABI.
// Compilation unit only: implementations live in their numerical domain directories.
#include "shared/abi.cuh"
#include "elementwise/math.cuh"
#include "convert/precision.cuh"
#include "random/distributions.cuh"
#include "random/dropout.cuh"
#include "indexing/tensor_map.cuh"
#include "reduction/tensor_rows.cuh"
#include "indexing/gather_scatter.cuh"
#include "reduction/normalize.cuh"
#include "sparse/diagonal.cuh"
#include "sparse/triangular.cuh"
#include "shared/blas_abi.cuh"
#include "elementwise/combination.cuh"
#include "reduction/fused.cuh"
#include "blas/level1/dotpair.cuh"
#include "elementwise/extended.cuh"
#include "reduction/statistics.cuh"
#include "scan/prefix.cuh"
#include "sorting/merge.cuh"
#include "lapack/common.cuh"
#include "lapack/direct.cuh"
#include "lapack/householder.cuh"
#include "lapack/spectral.cuh"
#include "blas/level3/abi.cuh"
#include "blas/level1/complete.cuh"
#include "blas/level1/rotations.cuh"
#include "blas/level1/complex_extensions.cuh"
#include "blas/level2/structured.cuh"
#include "blas/level3/triangular.cuh"
#include "blas/level3/products.cuh"
#include "blas/level3/validation.cuh"
#include "blas/level3/solve.cuh"

#define L3_ENTRIES(T,S) \
 L3_LINEAR_ENTRIES(T,S) \
 L3_VALIDATION_ENTRIES(T,S) \
 L3_SOLVE_ENTRIES(T,S)
L3_ENTRIES(float,f32)
L3_ENTRIES(double,f64)
L3_ENTRIES(BLASComplex<float>,c64)
L3_ENTRIES(BLASComplex<double>,c128)
#undef L3_ENTRIES
#undef L3_LINEAR_ENTRIES
#undef L3_VALIDATION_ENTRIES
#undef L3_SOLVE_ENTRIES
#undef BLAS_ARGS
#undef BLAS_PARAMS
