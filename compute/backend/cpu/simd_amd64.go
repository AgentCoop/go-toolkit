//go:build amd64

package cpu

// These routines consume complete vector-length blocks only. The caller
// checks CPU/OS capability and handles tails and cancellation in Go.
func axpy32AVX2(y, x []float32, alpha float32)
func axpy64AVX2(y, x []float64, alpha float64)
func scale32AVX2(x []float32, alpha float32)
func scale64AVX2(x []float64, alpha float64)
func axpy32AVX512(y, x []float32, alpha float32)
func axpy64AVX512(y, x []float64, alpha float64)
func scale32AVX512(x []float32, alpha float32)
func scale64AVX512(x []float64, alpha float64)
