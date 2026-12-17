package funcopt_test

import (
	"go-toolkit/lang/funcopt"
	"testing"
)

func TestApplyInOrder(t *testing.T) {
	type Config struct{ N int }
	c := Config{N: 2}
	funcopt.Apply(&c,
		func(p *Config) { p.N += 3 },
		func(p *Config) { p.N *= 4 },
	)
	if c.N != 20 {
		t.Fatalf("got %d, want 20", c.N)
	}
	funcopt.Apply(&c)
	if c.N != 20 {
		t.Fatal("empty options changed config")
	}
}
