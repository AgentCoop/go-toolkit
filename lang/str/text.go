package str

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// IsBlank reports whether s is empty or entirely Unicode whitespace.
func IsBlank(s string) bool { return strings.TrimSpace(s) == "" }

// FirstNonBlank returns the first nonblank string, unchanged, or "".
func FirstNonBlank(values ...string) string {
	for _, s := range values {
		if !IsBlank(s) {
			return s
		}
	}
	return ""
}

// DefaultIfBlank returns fallback if s is blank, otherwise s unchanged.
func DefaultIfBlank(s, fallback string) string {
	if IsBlank(s) {
		return fallback
	}
	return s
}

// NormalizeWhitespace removes surrounding whitespace and collapses runs
// of Unicode whitespace into one ASCII space.
func NormalizeWhitespace(s string) string { return strings.Join(strings.Fields(s), " ") }

// NormalizeLineEndings converts CRLF and bare CR to LF.
func NormalizeLineEndings(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(s, "\r\n", "\n"), "\r", "\n")
}

// SplitLines recognizes LF, CRLF and bare CR. It preserves empty lines,
// including a final empty line; an empty input yields one empty line.
func SplitLines(s string) []string { return strings.Split(NormalizeLineEndings(s), "\n") }

// Reverse reverses Unicode code points, not grapheme clusters. Invalid
// UTF-8 bytes are replaced with U+FFFD.
func Reverse(s string) string {
	r := []rune(s)
	for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {
		r[i], r[j] = r[j], r[i]
	}
	return string(r)
}

// SliceRunes returns the substring in the half-open rune interval [start,end).
// Invalid bounds return an error. Invalid UTF-8 bytes count as one rune each;
// the returned substring preserves original bytes.
func SliceRunes(s string, start, end int) (string, error) {
	if start < 0 || end < start {
		return "", fmt.Errorf("str: invalid rune range [%d,%d)", start, end)
	}
	i, lo := 0, -1
	for offset := range s {
		if i == start {
			lo = offset
		}
		if i == end {
			return s[lo:offset], nil
		}
		i++
	}
	if i == start {
		lo = len(s)
	}
	if i == end {
		return s[lo:], nil
	}
	return "", fmt.Errorf("str: rune range [%d,%d) exceeds length %d", start, end, i)
}

// Truncate returns at most n runes without splitting UTF-8 sequences.
// Nonpositive n returns ""; original bytes in the selected prefix are preserved.
func Truncate(s string, n int) string {
	if n <= 0 {
		return ""
	}
	i := 0
	for offset := range s {
		if i == n {
			return s[:offset]
		}
		i++
	}
	return s
}

// Ellipsize truncates to at most n runes including a final Unicode ellipsis
// when text was omitted. Nonpositive n returns "".
func Ellipsize(s string, n int) string {
	if n <= 0 {
		return ""
	}
	prefix := Truncate(s, n)
	if len(prefix) == len(s) {
		return s
	}
	return Truncate(prefix, n-1) + "…"
}

// PadLeft prepends pad until s has at least width runes. It never truncates.
// An invalid pad rune is encoded as U+FFFD, as in string(pad).
func PadLeft(s string, width int, pad rune) string {
	n := utf8.RuneCountInString(s)
	if width <= n {
		return s
	}
	return strings.Repeat(string(pad), width-n) + s
}

// PadRight appends pad until s has at least width runes. It never truncates.
func PadRight(s string, width int, pad rune) string {
	n := utf8.RuneCountInString(s)
	if width <= n {
		return s
	}
	return s + strings.Repeat(string(pad), width-n)
}

// IsASCII reports whether every byte is ASCII. Empty input is ASCII.
func IsASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

// IsAlpha reports whether s is nonempty and contains only Unicode letters.
func IsAlpha(s string) bool { return allRunes(s, unicode.IsLetter) }

// IsDigits reports whether s is nonempty and contains only Unicode decimal digits.
func IsDigits(s string) bool { return allRunes(s, unicode.IsDigit) }

// IsAlphanumeric reports whether s is nonempty and contains only Unicode
// letters or decimal digits. Combining marks are not letters or digits.
func IsAlphanumeric(s string) bool {
	return allRunes(s, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) })
}

func allRunes(s string, predicate func(rune) bool) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !predicate(r) {
			return false
		}
	}
	return true
}
