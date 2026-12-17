package str_test

import (
	"strings"
	"testing"

	"go-toolkit/lang/str"
)

func TestCommonAffixes(t *testing.T) {
	for _, tt := range []struct{ a, b, prefix, suffix string }{
		{"hello", "help", "hel", ""},
		{"walking", "talking", "", "alking"},
		{"éa🙂", "éb🙂", "é", "🙂"},
		{"é", "ê", "", ""},
		{"é", "©", "", ""},
		{"", "a", "", ""},
		{"same", "same", "same", "same"},
		{"\xffx", "\xffy", "\xff", ""},
		{"\xff", "\xfe", "", ""},
	} {
		if p := str.CommonPrefix(tt.a, tt.b); p != tt.prefix {
			t.Fatalf("prefix %q %q: %q != %q", tt.a, tt.b, p, tt.prefix)
		}
		if s := str.CommonSuffix(tt.a, tt.b); s != tt.suffix {
			t.Fatalf("suffix %q %q: %q != %q", tt.a, tt.b, s, tt.suffix)
		}
	}
}

func TestLevenshtein(t *testing.T) {
	for _, tt := range []struct {
		a, b     string
		distance int
	}{
		{"kitten", "sitting", 3}, {"resitor", "resistor", 1}, {"", "", 0}, {"", "界🙂", 2},
		{"same", "same", 0}, {"ab", "ba", 2}, {"café", "cafe", 1}, {"界🙂", "界😃", 1},
		{"é", "e\u0301", 2}, {"\xff", "�", 0},
	} {
		if got := str.Levenshtein(tt.a, tt.b); got != tt.distance {
			t.Fatal(tt, got)
		}
		if got := str.Levenshtein(tt.b, tt.a); got != tt.distance {
			t.Fatal("asymmetric", tt, got)
		}
	}
}

func FuzzCommonAffixes(f *testing.F) {
	f.Add("éx🙂", "éy🙂")
	f.Add("\xff", "\xfe")
	f.Fuzz(func(t *testing.T, a, b string) {
		prefix, suffix := str.CommonPrefix(a, b), str.CommonSuffix(a, b)
		if !strings.HasPrefix(a, prefix) || !strings.HasPrefix(b, prefix) || !strings.HasSuffix(a, suffix) || !strings.HasSuffix(b, suffix) {
			t.Fatal(prefix, suffix)
		}
		if str.CommonPrefix(b, a) != prefix || str.CommonSuffix(b, a) != suffix {
			t.Fatal("asymmetric")
		}
	})
}
