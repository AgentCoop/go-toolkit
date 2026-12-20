// Package autodiff defines contracts shared by first-order automatic differentiation.
package autodiff

import "errors"

var (
	ErrDimension    = errors.New("autodiff: invalid dimensions")
	ErrContext      = errors.New("autodiff: nil context")
	ErrNonFinite    = errors.New("autodiff: nonfinite value or derivative")
	ErrForeignValue = errors.New("autodiff: foreign, expired or invalid value")
	ErrNoGradient   = errors.New("autodiff: gradient unavailable")
	ErrClosed       = errors.New("autodiff: tape closed")
	ErrOperation    = errors.New("autodiff: unsupported operation")
)
