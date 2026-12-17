package slice_test

import (
	"errors"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"go-toolkit/lang/slice"
)

type numbers []int

func TestTransforms(t *testing.T) {
	in := numbers{1, 2, 3, 4, 5}
	even := func(v int) bool { return v%2 == 0 }
	if got := slice.Map(in, strconv.Itoa); !slices.Equal(got, []string{"1", "2", "3", "4", "5"}) {
		t.Fatal(got)
	}
	if got := slice.FlatMap([]int{1, 2}, func(v int) []int { return []int{v, -v} }); !slices.Equal(got, []int{1, -1, 2, -2}) {
		t.Fatal(got)
	}
	var filtered numbers = slice.Filter(in, even)
	if !slices.Equal(filtered, []int{2, 4}) {
		t.Fatal(filtered)
	}
	filtered[0] = 99
	if in[1] != 2 {
		t.Fatal("filter aliases input")
	}
	yes, no := slice.Partition(in, even)
	if !slices.Equal(yes, []int{2, 4}) || !slices.Equal(no, []int{1, 3, 5}) {
		t.Fatal(yes, no)
	}
	if got := slice.Reduce(in, "", func(acc string, v int) string { return acc + strconv.Itoa(v) }); got != "12345" {
		t.Fatal(got)
	}
	if got, ok := slice.Find(in, even); !ok || got != 2 {
		t.Fatal(got, ok)
	}
	if _, ok := slice.Find(in, func(int) bool { return false }); ok {
		t.Fatal("unexpected match")
	}
	if !slice.Any(in, even) || slice.All(in, even) || slice.Count(in, even) != 2 {
		t.Fatal("predicate functions")
	}
	if slice.Any([]int(nil), even) || !slice.All([]int(nil), even) {
		t.Fatal("empty predicates")
	}
	if !slices.Equal(slice.ToAny([]int{1, 2}), []any{1, 2}) {
		t.Fatal("ToAny")
	}
}

func TestMapErrAndGather(t *testing.T) {
	sentinel := errors.New("bad value")
	calls := 0
	got, err := slice.MapErr([]int{1, 2, 3}, func(v int) (string, error) {
		calls++
		if v == 2 {
			return "", sentinel
		}
		return strconv.Itoa(v), nil
	})
	if got != nil || !errors.Is(err, sentinel) || !strings.Contains(err.Error(), "element 1") || calls != 2 {
		t.Fatal(got, err, calls)
	}
	got, err = slice.MapErr([]int{1, 2}, func(v int) (string, error) { return strconv.Itoa(v), nil })
	if err != nil || !slices.Equal(got, []string{"1", "2"}) {
		t.Fatal(got, err)
	}
	values, err := slice.Gather([]string{"a", "b", "c"}, []int{2, 0, 2})
	if err != nil || !slices.Equal(values, []string{"c", "a", "c"}) {
		t.Fatal(values, err)
	}
	for _, idx := range []int{-1, 3} {
		if v, err := slice.Gather([]string{"a", "b", "c"}, []int{0, idx}); v != nil || err == nil {
			t.Fatal(v, err)
		}
	}
	if got := slice.Zip([]int{1, 2, 3}, []string{"a", "b"}); !reflect.DeepEqual(got, []slice.Pair[int, string]{{First: 1, Second: "a"}, {First: 2, Second: "b"}}) {
		t.Fatal(got)
	}
}

func TestInPlaceClearsReferences(t *testing.T) {
	a, b, c := 1, 2, 3
	input := []*int{&a, &b, &c}
	out := slice.FilterInPlace(input, func(v *int) bool { return *v%2 != 0 })
	if len(out) != 2 || out[0] != &a || out[1] != &c || input[2] != nil {
		t.Fatal("bad compaction")
	}
	out = slice.RemoveSwap(out, 0)
	if len(out) != 1 || out[0] != &c || input[1] != nil {
		t.Fatal("bad swap removal")
	}
}

func TestNilAndEmpty(t *testing.T) {
	var in numbers
	pred := func(int) bool { t.Fatal("callback for empty input"); return false }
	if slice.Map(in, strconv.Itoa) != nil || slice.Filter(in, pred) != nil || slice.FilterInPlace(in, pred) != nil || slice.ToAny(in) != nil || slice.Unique(in) != nil {
		t.Fatal("nil not preserved")
	}
	a, b := slice.Partition(in, pred)
	if a != nil || b != nil {
		t.Fatal("nil partition")
	}
	if v, e := slice.Convert[int, string](in); v != nil || e != nil {
		t.Fatal(v, e)
	}
	empty := numbers{}
	if slice.Map(empty, strconv.Itoa) == nil || slice.Filter(empty, pred) == nil || slice.Unique(empty) == nil {
		t.Fatal("empty result should be nonnil")
	}
}
