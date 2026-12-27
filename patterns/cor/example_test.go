package cor_test

import (
	"fmt"
	"strings"

	"go-toolkit/patterns/cor"
)

func ExampleChain_PassThrough() {
	type request struct{ text string }
	c := cor.New[*request, string]()
	if err := c.Append(
		cor.FuncHandler[*request, string]{
			ID: "trim",
			Handle: func(next cor.NextFn, r *request) error {
				r.text = strings.TrimSpace(r.text)
				return next()
			},
		},
		cor.FuncHandler[*request, string]{
			ID: "uppercase",
			Handle: func(next cor.NextFn, r *request) error {
				r.text = strings.ToUpper(r.text)
				return next()
			},
		},
	); err != nil {
		panic(err)
	}

	r := &request{text: "  hello  "}
	if err := c.PassThrough(r); err != nil {
		panic(err)
	}
	fmt.Println(r.text)
	// Output: HELLO
}
