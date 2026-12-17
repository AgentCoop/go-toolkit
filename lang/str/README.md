# String utilities

`go-toolkit/lang/str` complements the standard `strings`, `unicode` and
`strconv` packages. It includes a redesign of mesh-master's
`pkg/lang/string.ToSnakeCase` and additional functions. The package is named
str rather than string to avoid shadowing the predeclared string type.

## Functions

- Identifier/label casing: Words, ToSnakeCase, ToKebabCase,
  ToScreamingSnakeCase, ToPascalCase, ToCamelCase, ToTitleCase.
- Whitespace and lines: IsBlank, FirstNonBlank, DefaultIfBlank,
  NormalizeWhitespace, NormalizeLineEndings, SplitLines.
- Rune operations: Reverse, SliceRunes, Truncate, Ellipsize, PadLeft, PadRight.
- Validation: IsASCII, IsAlpha, IsDigits, IsAlphanumeric.
- Comparison: CommonPrefix, CommonSuffix, Levenshtein.

```go
str.ToSnakeCase("HTTPServer2Port") // "http_server2_port"
str.ToCamelCase("HTTP_server")    // "httpServer"
str.ToPascalCase("usb-c port")    // "UsbCPort"
str.Ellipsize("abcdef", 4)        // "abc…"
str.Levenshtein("resitor", "resistor") // 1
```

Casing splits at separators, lower/digit-to-upper transitions, and acronym
boundaries before an upper followed by a lowercase letter. Numbers remain
with the preceding word. It normalizes acronym spelling (HTTP -> Http in
Pascal case), but is not locale-aware. Word conversion preserves combining
marks attached to a word; invalid UTF-8 bytes act as separators.

Rune operations are based on Unicode code points, not grapheme clusters or
display width. Reverse can rearrange combining marks. Padding/truncation
does not measure terminal columns. No Unicode normalization is performed.
SliceRunes, Truncate, CommonPrefix and CommonSuffix preserve the selected
original bytes; invalid UTF-8 bytes count as individual rune errors.
Reverse and Levenshtein decode invalid bytes as U+FFFD. See function comments
for exact boundary semantics.

Levenshtein uses one dynamic-programming row and is intended for small
identifiers and diagnostic suggestions, not enormous untrusted inputs.
Use standard strings operations for searching, replacing, splitting by
literal delimiters, and joining; no wrappers are provided for those.

No external dependencies. No mutable global state. All operations are
safe for concurrent calls.
