// Package learning defines common numerical learning errors. Individual
// model families expose concrete model types and their own training APIs.
package learning

import "errors"

var (
	ErrDimension      = errors.New("learning: invalid dimensions")
	ErrNonFinite      = errors.New("learning: nonfinite input or result")
	ErrInvalidOption  = errors.New("learning: invalid option")
	ErrInvalidLabel   = errors.New("learning: invalid label")
	ErrInvalidContext = errors.New("learning: nil context")
	ErrNotFitted      = errors.New("learning: model not fitted")
	ErrNoConvergence  = errors.New("learning: iteration limit reached")
)
