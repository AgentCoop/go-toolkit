package connectivity

import (
	"context"
	"slices"
	"testing"
)

type strongGraph [][]int

func (g strongGraph) Nodes() []int {
	n := make([]int, len(g))
	for i := range n {
		n[i] = i
	}
	return n
}
func (g strongGraph) Successors(i int) []int { return g[i] }
func TestStrongComponents(t *testing.T) {
	g := strongGraph{{1}, {0, 2}, {3}, {2, 4}, {}}
	groups, err := StrongComponents(context.Background(), g)
	if err != nil || len(groups) != 3 || !slices.Equal(groups[0], []int{0, 1}) || !slices.Equal(groups[1], []int{2, 3}) || !slices.Equal(groups[2], []int{4}) {
		t.Fatal(groups, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := StrongComponents(ctx, g); err != context.Canceled {
		t.Fatal(err)
	}
}
