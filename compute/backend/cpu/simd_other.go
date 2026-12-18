//go:build !amd64

package cpu

// Never called on a non-amd64 platform.
func axpy32AVX2(y, x []float32, alpha float32)   { panic("AVX2 unavailable") }
func axpy64AVX2(y, x []float64, alpha float64)   { panic("AVX2 unavailable") }
func scale32AVX2(x []float32, alpha float32)     { panic("AVX2 unavailable") }
func scale64AVX2(x []float64, alpha float64)     { panic("AVX2 unavailable") }
func axpy32AVX512(y, x []float32, alpha float32) { panic("AVX512 unavailable") }
func axpy64AVX512(y, x []float64, alpha float64) { panic("AVX512 unavailable") }
func scale32AVX512(x []float32, alpha float32)   { panic("AVX512 unavailable") }
func scale64AVX512(x []float64, alpha float64)   { panic("AVX512 unavailable") }
