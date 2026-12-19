package cuda

// Regenerate every embedded PTX module through the single Python entry point.
//go:generate python3 kernels/generate.py
