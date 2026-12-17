package str_test

import (
	"reflect"
	"testing"
	"unicode/utf8"

	"go-toolkit/lang/str"
)

func TestWhitespaceAndLines(t *testing.T) {
	if !str.IsBlank("") || !str.IsBlank("\t\n\u2003") || str.IsBlank(" x ") {
		t.Fatal("blank")
	}
	if got := str.FirstNonBlank("", "\t", " x ", "y"); got != " x " {
		t.Fatal(got)
	}
	if str.FirstNonBlank(" ", "") != "" || str.FirstNonBlank() != "" {
		t.Fatal("no nonblank")
	}
	if str.DefaultIfBlank(" ", "default") != "default" || str.DefaultIfBlank(" x ", "default") != " x " {
		t.Fatal("default")
	}
	if got := str.NormalizeWhitespace("\u2003 a\t  b\n c "); got != "a b c" {
		t.Fatal(got)
	}
	if got := str.NormalizeLineEndings("a\r\nb\rc\n"); got != "a\nb\nc\n" {
		t.Fatal(got)
	}
	if got := str.SplitLines("a\r\n\rb\n"); !reflect.DeepEqual(got, []string{"a", "", "b", ""}) {
		t.Fatal(got)
	}
	if got := str.SplitLines(""); !reflect.DeepEqual(got, []string{""}) {
		t.Fatal(got)
	}
}

func TestRuneEdits(t *testing.T) {
	s := "aé界🙂"
	if got := str.Reverse(s); got != "🙂界éa" {
		t.Fatal(got)
	}
	if got := str.Reverse("\xffa"); got != "a�" {
		t.Fatal(got)
	}
	for _, tt := range []struct {
		start, end int
		want       string
	}{{0, 4, s}, {1, 3, "é界"}, {4, 4, ""}, {0, 0, ""}, {2, 2, ""}} {
		got, err := str.SliceRunes(s, tt.start, tt.end)
		if err != nil || got != tt.want {
			t.Fatal(tt, got, err)
		}
	}
	for _, bounds := range [][2]int{{-1, 2}, {2, 1}, {0, 5}, {5, 5}} {
		if got, err := str.SliceRunes(s, bounds[0], bounds[1]); got != "" || err == nil {
			t.Fatal(bounds, got, err)
		}
	}
	if got, err := str.SliceRunes("", 0, 0); got != "" || err != nil {
		t.Fatal(got, err)
	}
	if got, err := str.SliceRunes("a\xffb", 1, 2); got != "\xff" || err != nil {
		t.Fatal(got, err)
	}
	for _, tt := range []struct {
		n          int
		trunc, ell string
	}{{-1, "", ""}, {0, "", ""}, {1, "a", "…"}, {2, "aé", "a…"}, {3, "aé界", "aé…"}, {4, s, s}, {20, s, s}} {
		if got := str.Truncate(s, tt.n); got != tt.trunc {
			t.Fatal(tt, got)
		}
		if got := str.Ellipsize(s, tt.n); got != tt.ell {
			t.Fatal(tt, got)
		}
	}
	if got := str.PadLeft("界", 3, 'é'); got != "éé界" {
		t.Fatal(got)
	}
	if got := str.PadRight("界", 3, '🙂'); got != "界🙂🙂" {
		t.Fatal(got)
	}
	if str.PadLeft(s, 2, ' ') != s || str.PadRight(s, -1, ' ') != s {
		t.Fatal("pad truncated")
	}
	if got := str.PadLeft("", 1, -1); got != "�" {
		t.Fatal(got)
	}
}

func TestValidation(t *testing.T) {
	for _, tt := range []struct {
		s                           string
		ascii, alpha, digits, alnum bool
	}{
		{"", true, false, false, false},
		{"abc", true, true, false, true},
		{"123", true, false, true, true},
		{"a1", true, false, false, true},
		{"é界", false, true, false, true},
		{"١٢٣", false, false, true, true},
		{"²", false, false, false, false},
		{"e\u0301", false, false, false, false},
		{"a b", true, false, false, false},
		{"\xff", false, false, false, false},
	} {
		got := [4]bool{str.IsASCII(tt.s), str.IsAlpha(tt.s), str.IsDigits(tt.s), str.IsAlphanumeric(tt.s)}
		if want := [4]bool{tt.ascii, tt.alpha, tt.digits, tt.alnum}; got != want {
			t.Fatal(tt, got, want)
		}
	}
}

func FuzzSliceRunes(f *testing.F) {
	f.Add("aé界🙂", 1, 3)
	f.Add("a\xffb", 1, 2)
	f.Add("", 0, 0)
	f.Fuzz(func(t *testing.T, s string, start, end int) {
		got, err := str.SliceRunes(s, start, end)
		offsets := make([]int, 0)
		for offset := range s {
			offsets = append(offsets, offset)
		}
		offsets = append(offsets, len(s))
		if start < 0 || end < start || end >= len(offsets) {
			if err == nil {
				t.Fatal("invalid bounds accepted")
			}
			return
		}
		if err != nil || got != s[offsets[start]:offsets[end]] || utf8.RuneCountInString(got) != end-start {
			t.Fatal(got, err)
		}
	})
}
