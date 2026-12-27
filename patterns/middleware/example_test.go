package middleware_test

import (
	"fmt"

	"go-toolkit/patterns/cor"
	"go-toolkit/patterns/middleware"
)

func ExampleMiddleware() {
	m := middleware.New[*[]string, string](true)
	element := func(id string) middleware.FuncElement[*[]string, string] {
		return middleware.FuncElement[*[]string, string]{
			ID: id,
			Request: func(next cor.NextFn, events *[]string) error {
				*events = append(*events, "request:"+id)
				return next()
			},
			Response: func(next cor.NextFn, events *[]string) error {
				*events = append(*events, "response:"+id)
				return next()
			},
		}
	}
	if err := m.Add(element("logging"), element("validation")); err != nil {
		panic(err)
	}
	var events []string
	if err := m.PassThroughRequestChain(&events); err != nil {
		panic(err)
	}
	if err := m.PassThroughResponseChain(&events); err != nil {
		panic(err)
	}
	fmt.Println(events)
	// Output: [request:logging request:validation response:validation response:logging]
}
