package slice_test

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"go-toolkit/lang/slice"
)

type small int8
type label string
type namedBool bool
type stringer string

func (s stringer) String() string { return string(s) }

func TestConvertSuccess(t *testing.T) {
	n, err := slice.Convert[string, small]([]string{"-128", "127"})
	if err != nil || !slices.Equal(n, []small{-128, 127}) {
		t.Fatal(n, err)
	}
	f, err := slice.Convert[any, float32]([]any{1, uint64(3), "2.5", float64(4)})
	if err != nil || !slices.Equal(f, []float32{1, 3, 2.5, 4}) {
		t.Fatal(f, err)
	}
	strs, err := slice.Convert[any, label]([]any{42, "hello", true})
	if err != nil || !slices.Equal(strs, []label{"42", "hello", "true"}) {
		t.Fatal(strs, err)
	}
	bs, err := slice.Convert[string, namedBool]([]string{"true", "0"})
	if err != nil || !slices.Equal(bs, []namedBool{true, false}) {
		t.Fatal(bs, err)
	}
	a, err := slice.Convert[string, any]([]string{"a", "b"})
	if err != nil || !reflect.DeepEqual(a, []any{"a", "b"}) {
		t.Fatal(a, err)
	}
	s, err := slice.Convert[any, fmt.Stringer]([]any{stringer("ok"), nil})
	if err != nil || s[0].String() != "ok" || s[1] != nil {
		t.Fatal(s, err)
	}
	var p *int
	ptrs, err := slice.Convert[any, *int]([]any{nil, p})
	if err != nil || len(ptrs) != 2 || ptrs[0] != nil || ptrs[1] != nil {
		t.Fatal(ptrs, err)
	}
	all, err := slice.Convert[any, any]([]any{nil, p})
	if err != nil || all[0] != nil || all[1] != p {
		t.Fatal(all, err)
	}
	ints, err := slice.Convert[float64, int64]([]float64{-math.Ldexp(1, 63), 0, math.Nextafter(math.Ldexp(1, 63), 0)})
	if err != nil || ints[0] != math.MinInt64 || ints[1] != 0 || ints[2] <= 0 {
		t.Fatal(ints, err)
	}
	u, err := slice.Convert[uint64, uint64]([]uint64{math.MaxUint64})
	if err != nil || u[0] != math.MaxUint64 {
		t.Fatal(u, err)
	}
}

func mustReject[O any](t *testing.T, v any) {
	t.Helper()
	got, err := slice.Convert[any, O]([]any{v})
	if err == nil || got != nil || !strings.Contains(err.Error(), "element 0") {
		t.Fatalf("expected rejection of %v (%T), got %v, %v", v, v, got, err)
	}
}
func TestConvertRejectsOverflowAndInvalid(t *testing.T) {
	for _, v := range []any{128, -129, uint64(128), 128.0, -129.0, 1.5, math.NaN(), math.Inf(1), math.Inf(-1), "128", "no", nil, true} {
		mustReject[small](t, v)
	}
	for _, v := range []any{-1, 256, uint64(256), -0.5, 256.0, "256", "-1", math.Inf(1), math.NaN()} {
		mustReject[uint8](t, v)
	}
	mustReject[int64](t, math.Ldexp(1, 63))
	mustReject[int64](t, uint64(math.MaxUint64))
	mustReject[uint64](t, math.Ldexp(1, 64))
	mustReject[float32](t, math.MaxFloat64)
	mustReject[float32](t, "1e100")
	mustReject[fmt.Stringer](t, 1)
	mustReject[bool](t, "maybe")
	v, err := slice.Convert[string, int]([]string{"1", "bad", "2"})
	if v != nil || err == nil || !strings.Contains(err.Error(), "element 1") {
		t.Fatal(v, err)
	}
}
