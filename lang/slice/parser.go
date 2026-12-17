package slice

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"go-toolkit/lang/funcopt"
)

// ParserOptions configures literal delimiter splitting.
type ParserOptions struct {
	splitN    int
	trimSpace bool
	skipEmpty bool
}

// WithSplitN follows strings.SplitN: negative means all, zero means none.
func (ParserOptions) WithSplitN(n int) funcopt.Option[ParserOptions] {
	return func(o *ParserOptions) { o.splitN = n }
}

// WithTrimSpace trims leading and trailing Unicode whitespace from each part.
func (ParserOptions) WithTrimSpace() funcopt.Option[ParserOptions] {
	return func(o *ParserOptions) { o.trimSpace = true }
}

// WithSkipEmpty discards empty parts after optional trimming.
func (ParserOptions) WithSkipEmpty() funcopt.Option[ParserOptions] {
	return func(o *ParserOptions) { o.skipEmpty = true }
}

// Parser stores the parts of a literal-delimited string. It is not a CSV or
// quoting-aware parser and is not concurrency-safe. Construct with NewParser.
type Parser struct {
	values    []string
	delimiter string
	original  string
}

// NewParser splits input on delimiter. An empty delimiter panics, as in
// the original mesh-master parser. By default empty parts are preserved.
func NewParser(input, delimiter string, opts ...funcopt.Option[ParserOptions]) *Parser {
	if delimiter == "" {
		panic(errors.New("slice: delimiter cannot be empty"))
	}
	config := ParserOptions{splitN: -1}
	funcopt.Apply(&config, opts...)
	values := strings.SplitN(input, delimiter, config.splitN)
	if config.trimSpace {
		for i, v := range values {
			values[i] = strings.TrimSpace(v)
		}
	}
	if config.skipEmpty {
		values = FilterInPlace(values, func(v string) bool { return v != "" })
	}
	return &Parser{values: values, delimiter: delimiter, original: input}
}

// Add appends a value verbatim without parsing or applying construction options.
func (p *Parser) Add(value string) { p.values = append(p.values, value) }

// Values returns a detached snapshot of the parts.
func (p *Parser) Values() []string { return slices.Clone(p.values) }

// Original returns the initial unmodified input, including for derived parsers.
func (p *Parser) Original() string { return p.original }

// String returns the current delimited representation.
func (p *Parser) String() string { return p.Join() }

// Join reassembles the current values using the original delimiter.
func (p *Parser) Join() string { return strings.Join(p.values, p.delimiter) }

// Len returns the number of parts.
func (p *Parser) Len() int { return len(p.values) }

// At retrieves a part or returns an error for an invalid index.
func (p *Parser) At(index int) (string, error) {
	if index < 0 || index >= len(p.values) {
		return "", fmt.Errorf("slice: index %d out of bounds (length %d)", index, len(p.values))
	}
	return p.values[index], nil
}

// Contains reports whether a part matches value exactly.
func (p *Parser) Contains(value string) bool { return slices.Contains(p.values, value) }

// Map returns a new parser containing transformed parts.
func (p *Parser) Map(fn func(string) string) *Parser {
	return &Parser{values: Map(p.values, fn), delimiter: p.delimiter, original: p.original}
}

// Filter returns a new parser containing only matching parts.
func (p *Parser) Filter(fn func(string) bool) *Parser {
	return &Parser{values: Filter(p.values, fn), delimiter: p.delimiter, original: p.original}
}
