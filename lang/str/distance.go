package str

import "unicode/utf8"

// CommonPrefix returns the longest byte-identical prefix ending at a rune
// boundary in both strings. Invalid UTF-8 bytes count as individual runes.
func CommonPrefix(a, b string) string {
	i := 0
	for i < len(a) && i < len(b) {
		_, an := utf8.DecodeRuneInString(a[i:])
		_, bn := utf8.DecodeRuneInString(b[i:])
		if an != bn || a[i:i+an] != b[i:i+bn] {
			break
		}
		i += an
	}
	return a[:i]
}

// CommonSuffix returns the longest byte-identical suffix starting at a rune
// boundary in both strings. Invalid UTF-8 bytes count as individual runes.
func CommonSuffix(a, b string) string {
	i, j := len(a), len(b)
	for i > 0 && j > 0 {
		_, an := utf8.DecodeLastRuneInString(a[:i])
		_, bn := utf8.DecodeLastRuneInString(b[:j])
		if an != bn || a[i-an:i] != b[j-bn:j] {
			break
		}
		i -= an
		j -= bn
	}
	return a[i:]
}

// Levenshtein returns the minimum number of rune insertions, deletions and
// substitutions to transform a into b. Time O(m*n), auxiliary space
// O(min(m,n)), where m and n are rune counts. Invalid UTF-8 bytes decode
// as U+FFFD, and canonically equivalent Unicode strings are not normalized.
func Levenshtein(a, b string) int {
	if a == b {
		return 0
	}
	m, n := utf8.RuneCountInString(a), utf8.RuneCountInString(b)
	if m > n {
		a, b = b, a
		m, n = n, m
	}
	if m == 0 {
		return n
	}
	short := []rune(a)
	row := make([]int, m+1)
	for i := range row {
		row[i] = i
	}
	i := 0
	for _, r := range b {
		i++
		diagonal := row[0]
		row[0] = i
		for j, q := range short {
			old := row[j+1]
			cost := 0
			if q != r {
				cost = 1
			}
			row[j+1] = min(old+1, row[j]+1, diagonal+cost)
			diagonal = old
		}
	}
	return row[m]
}
