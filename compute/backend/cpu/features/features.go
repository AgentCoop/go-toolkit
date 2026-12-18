// Package features reports CPU capabilities available to Go and native kernels.
package features

// AVX2 reports whether the processor and OS support AVX2/YMM state.
func AVX2() bool { return avx2 }

// AVX512 reports AVX-512F with operating-system support for ZMM/opmask state.
func AVX512() bool { return avx512 }
