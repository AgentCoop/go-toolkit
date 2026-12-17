package str_test

import (
	"reflect"
	"testing"

	"go-toolkit/lang/str"
)

func TestCaseConversions(t *testing.T) {
	tests := []struct{ input, snake, kebab, camel, pascal, title, screaming string }{
		{"HTTPServer2Port", "http_server2_port", "http-server2-port", "httpServer2Port", "HttpServer2Port", "Http Server2 Port", "HTTP_SERVER2_PORT"},
		{"XMLHttpRequest", "xml_http_request", "xml-http-request", "xmlHttpRequest", "XmlHttpRequest", "Xml Http Request", "XML_HTTP_REQUEST"},
		{" foo__BAR-baz  ", "foo_bar_baz", "foo-bar-baz", "fooBarBaz", "FooBarBaz", "Foo Bar Baz", "FOO_BAR_BAZ"},
		{"ÜberHTTPServer", "über_http_server", "über-http-server", "überHttpServer", "ÜberHttpServer", "Über Http Server", "ÜBER_HTTP_SERVER"},
		{"", "", "", "", "", "", ""},
		{" ---_ ", "", "", "", "", "", ""},
		{"version2ID", "version2_id", "version2-id", "version2Id", "Version2Id", "Version2 Id", "VERSION2_ID"},
		{"fooA", "foo_a", "foo-a", "fooA", "FooA", "Foo A", "FOO_A"},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got := []string{str.ToSnakeCase(tt.input), str.ToKebabCase(tt.input), str.ToCamelCase(tt.input), str.ToPascalCase(tt.input), str.ToTitleCase(tt.input), str.ToScreamingSnakeCase(tt.input)}
			want := []string{tt.snake, tt.kebab, tt.camel, tt.pascal, tt.title, tt.screaming}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("got %q want %q", got, want)
			}
		})
	}
}

func TestWordsUnicode(t *testing.T) {
	for _, tt := range []struct {
		input string
		want  []string
	}{
		{"fooBar", []string{"foo", "Bar"}},
		{"ABc", []string{"A", "Bc"}},
		{"e\u0301Test", []string{"e\u0301", "Test"}},
		{"AB\u0301c", []string{"A", "B\u0301c"}},
		{"\u0301", nil},
		{"one\xfftwo", []string{"one", "two"}},
		{"ǅTest", []string{"ǅ", "Test"}},
		{"東京 42", []string{"東京", "42"}},
	} {
		if got := str.Words(tt.input); !reflect.DeepEqual(got, tt.want) {
			t.Errorf("Words(%q)=%q want %q", tt.input, got, tt.want)
		}
	}
}
