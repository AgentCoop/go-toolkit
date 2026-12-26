// Package modelio defines the versioned fitted-state wire format.
package modelio

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/ds/matrix/dense"
	"io"
	"math"
	"slices"
)

const Version = 1

type envelope struct {
	Version int
	Kind    string
	State   json.RawMessage
}

func Encode(kind string, state any) ([]byte, error) {
	v, err := json.Marshal(state)
	if err != nil {
		return nil, err
	}
	return json.Marshal(envelope{Version, kind, v})
}
func strict(b []byte, dst any) error {
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		return learning.ErrInvalidOption
	}
	return nil
}
func Decode(b []byte, kind string, state any) error {
	var e envelope
	if err := strict(b, &e); err != nil {
		return err
	}
	if e.Version != Version || e.Kind != kind || len(e.State) == 0 || bytes.Equal(bytes.TrimSpace(e.State), []byte("null")) {
		return fmt.Errorf("%w: unsupported fitted state version or model type", learning.ErrInvalidOption)
	}
	return strict(e.State, state)
}

type Matrix struct {
	Rows, Cols int
	Values     []float64
}

func Pack(m dense.Matrix[float64]) Matrix { return Matrix{m.Rows(), m.Cols(), m.Data()} }
func (m Matrix) Unpack() (dense.Matrix[float64], error) {
	if err := check.Values(m.Values); err != nil {
		return dense.Matrix[float64]{}, err
	}
	v, err := dense.New(m.Rows, m.Cols, m.Values)
	if err != nil {
		return v, learning.ErrDimension
	}
	return v, nil
}
func Vector(v []float64, n int) bool { return n > 0 && len(v) == n && check.Values(v) == nil }
func Positive(v []float64, n int) bool {
	if !Vector(v, n) {
		return false
	}
	for _, x := range v {
		if x <= 0 {
			return false
		}
	}
	return true
}
func Classes(c []int) bool {
	return len(c) > 0 && slices.IsSorted(c) && len(slices.Compact(slices.Clone(c))) == len(c)
}
func Probabilities(v []float64, n int) bool {
	if !Vector(v, n) {
		return false
	}
	sum := 0.
	for _, x := range v {
		if x < 0 || x > 1 {
			return false
		}
		sum += x
	}
	return math.Abs(sum-1) < 1e-8
}
