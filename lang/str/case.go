// Package str provides string utilities that complement Go's strings package.
// Rune-oriented operations count Unicode code points, not grapheme clusters
// or terminal display columns. Case conversion is Unicode-aware but not
// locale-sensitive and does not perform Unicode normalization.
package str

import (
	"strings"
	"unicode"
)

// Words splits text into words at non-letter/non-number separators and case
// transitions. Acronyms stay together (HTTPServer -> HTTP, Server). Digits
// stay with the preceding word (Version2ID -> Version2, ID). Combining marks
// following a word character stay attached. Invalid UTF-8 bytes act as separators.
func Words(s string) []string {
	runes := []rune(s)
	var words []string
	start := -1
	var prev rune
	for i, r := range runes {
		if unicode.IsMark(r) && start >= 0 {
			continue
		}
		if !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			if start >= 0 {
				words = append(words, string(runes[start:i]))
				start = -1
			}
			continue
		}
		if start < 0 {
			start = i
			prev = r
			continue
		}
		if upper(r) {
			boundary := unicode.IsLower(prev) || unicode.IsNumber(prev)
			if !boundary && upper(prev) {
				j := i + 1
				for j < len(runes) && unicode.IsMark(runes[j]) {
					j++
				}
				boundary = j < len(runes) && unicode.IsLower(runes[j])
			}
			if boundary {
				words = append(words, string(runes[start:i]))
				start = i
			}
		}
		prev = r
	}
	if start >= 0 {
		words = append(words, string(runes[start:]))
	}
	return words
}

func upper(r rune) bool { return unicode.IsUpper(r) || unicode.IsTitle(r) }

func joinLower(s, separator string) string {
	words := Words(s)
	for i, w := range words {
		words[i] = strings.ToLower(w)
	}
	return strings.Join(words, separator)
}

// ToSnakeCase converts words to lower_case_with_underscores.
func ToSnakeCase(s string) string { return joinLower(s, "_") }

// ToKebabCase converts words to lower-case-with-hyphens.
func ToKebabCase(s string) string { return joinLower(s, "-") }

// ToScreamingSnakeCase converts words to UPPER_CASE_WITH_UNDERSCORES.
func ToScreamingSnakeCase(s string) string { return strings.ToUpper(ToSnakeCase(s)) }

// ToPascalCase converts words to UpperCamelCase, normalizing acronyms.
func ToPascalCase(s string) string {
	var b strings.Builder
	for _, w := range Words(s) {
		b.WriteString(titleWord(w))
	}
	return b.String()
}

// ToCamelCase converts words to lowerCamelCase, normalizing acronyms.
func ToCamelCase(s string) string {
	var b strings.Builder
	for i, w := range Words(s) {
		if i == 0 {
			b.WriteString(strings.ToLower(w))
		} else {
			b.WriteString(titleWord(w))
		}
	}
	return b.String()
}

// ToTitleCase converts words to space-separated, title-cased words.
// It is intended for identifiers and labels, not linguistic title casing.
func ToTitleCase(s string) string {
	words := Words(s)
	for i, w := range words {
		words[i] = titleWord(w)
	}
	return strings.Join(words, " ")
}

func titleWord(s string) string {
	runes := []rune(strings.ToLower(s))
	if len(runes) > 0 {
		runes[0] = unicode.ToTitle(runes[0])
	}
	return string(runes)
}
