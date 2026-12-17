package slice_test

import (
	"slices"
	"strings"
	"testing"

	"go-toolkit/lang/slice"
)

func TestInsertionOwnsBackingStorage(t *testing.T) {
	for _, idx := range []int{-1, 0, 2, 99} {
		full := []int{1, 2, 3, 444}
		in := full[:3]
		out := slice.InsertAfter(in, 99, idx)
		if full[3] != 444 {
			t.Fatal("append overwrote hidden backing storage")
		}
		out[0] = -1
		if in[0] != 1 {
			t.Fatal("insert aliases input")
		}
	}
	if got := slice.InsertBefore([]int{1, 2}, 3, 2); !slices.Equal(got, []int{1, 2, 3}) {
		t.Fatal(got)
	}
	if got := slice.Prepend(0, []int{1, 2}); !slices.Equal(got, []int{0, 1, 2}) {
		t.Fatal(got)
	}
}

func TestMovesExhaustive(t *testing.T) {
	for n := 1; n <= 12; n++ {
		for from := 0; from < n; from++ {
			for to := 0; to < n; to++ {
				input := make([]int, n)
				for i := range input {
					input[i] = i
				}
				want := slices.Delete(slices.Clone(input), from, from+1)
				want = slices.Insert(want, to, from)
				slice.Move(input, from, to)
				if !slices.Equal(input, want) {
					t.Fatalf("n=%d from=%d to=%d got %v want %v", n, from, to, input, want)
				}
			}
			for after := -1; after < n; after++ {
				input := make([]int, n)
				for i := range input {
					input[i] = i
				}
				want := slices.Clone(input)
				if from != after {
					want = slices.Delete(want, from, from+1)
					target := 0
					if after >= 0 {
						target = slices.Index(want, after) + 1
					}
					want = slices.Insert(want, target, from)
				}
				slice.MoveElementAfterIndex(input, after, from)
				if !slices.Equal(input, want) {
					t.Fatalf("n=%d from=%d after=%d got %v want %v", n, from, after, input, want)
				}
			}
		}
	}
}

func TestParserOwnershipAndOptions(t *testing.T) {
	input := " a : : b : "
	p := slice.NewParser(input, ":", slice.ParserOptions{}.WithTrimSpace(), slice.ParserOptions{}.WithSkipEmpty())
	if !slices.Equal(p.Values(), []string{"a", "b"}) || p.Original() != input || p.String() != "a:b" {
		t.Fatal(p.Values(), p.Original(), p.String())
	}
	p.Values()[0] = "changed"
	p.Add("c")
	if p.String() != "a:b:c" || p.Original() != input {
		t.Fatal(p.String(), p.Original())
	}
	q := p.Map(strings.ToUpper)
	q.Add("D")
	if q.String() != "A:B:C:D" || p.String() != "a:b:c" || q.Original() != input {
		t.Fatal(q, p)
	}
	if v := slice.NewParser("a:b", ":", slice.ParserOptions{}.WithSplitN(0)); v.Len() != 0 || v.Values() != nil {
		t.Fatal(v.Values())
	}
	if v := slice.NewParser("a:b:c", ":", slice.ParserOptions{}.WithSplitN(2)); !slices.Equal(v.Values(), []string{"a", "b:c"}) {
		t.Fatal(v.Values())
	}
}

func TestByteUtilities(t *testing.T) {
	if !slice.IsZero(nil) || !slice.IsZero([]byte{0, 0}) || slice.IsZero([]byte{0, 1, 0}) {
		t.Fatal("IsZero")
	}
	b, err := slice.RandomByteSlice(32)
	if err != nil || len(b) != 32 {
		t.Fatal(len(b), err)
	}
	if b, err := slice.RandomByteSlice(-1); b != nil || err == nil {
		t.Fatal(b, err)
	}
	if b, err := slice.RandomByteSlice(0); len(b) != 0 || err != nil {
		t.Fatal(b, err)
	}
}
