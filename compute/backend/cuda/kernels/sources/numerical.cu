// Reference numerical kernels. Generated PTX is embedded, with no toolkit
// required at runtime. All entries use the existing vector launch ABI.
// Compilation unit only: semantic implementations live in their family directories.
#include "shared/abi.cuh"
#include "elementwise/math.cuh"
#include "representation/convert.cuh"
#include "generation/random.cuh"
#include "representation/indexed.cuh"
#include "aggregate/dotpair.cuh"
#include "aggregate/normalize.cuh"
#include "representation/diagonal.cuh"
#include "solve/sparse_triangular.cuh"
#include "shared/level3_abi.cuh"
#include "shared/level3_triangular.cuh"
#include "linear/level3.cuh"
#include "aggregate/level3_validation.cuh"
#include "solve/level3.cuh"

#define L3_ENTRIES(T,S) \
 L3_LINEAR_ENTRIES(T,S) \
 L3_VALIDATION_ENTRIES(T,S) \
 L3_SOLVE_ENTRIES(T,S)
L3_ENTRIES(float,f32)
L3_ENTRIES(double,f64)
L3_ENTRIES(L3Complex<float>,c64)
L3_ENTRIES(L3Complex<double>,c128)
#undef L3_ENTRIES
#undef L3_LINEAR_ENTRIES
#undef L3_VALIDATION_ENTRIES
#undef L3_SOLVE_ENTRIES
#undef L3_ARGS
#undef L3_PARAMS
