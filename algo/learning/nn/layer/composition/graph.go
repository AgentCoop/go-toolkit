// Package composition provides directed acyclic layer graphs.
package composition

import (
	"context"
	"errors"
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/nn/layer"
	"go-toolkit/algo/learning/nn/parameter"
	ad "go-toolkit/algo/numeric/differentiation/autodiff/reverse/accelerated"
	"go-toolkit/compute"
	"math"
	"strings"
)

const Input = "input"

type Merge uint8

const (
	Single Merge = iota
	Add
	Concat
)

// Node consumes preceding named nodes in topological order, merges their
// outputs and optionally applies a layer. A nil Layer is an identity.
type Node struct {
	Name   string
	Inputs []string
	Merge  Merge
	Layer  layer.Layer
}
type Graph struct {
	nodes  []Node
	output string
}

func NewGraph(nodes []Node, output string) Graph {
	c := append([]Node(nil), nodes...)
	for i := range c {
		c[i].Inputs = append([]string(nil), c[i].Inputs...)
	}
	return Graph{c, output}
}

// Residual adds the result of l to its input; both widths must agree.
func Residual(l layer.Layer) Graph {
	return NewGraph([]Node{{Name: "branch", Inputs: []string{Input}, Layer: l}, {Name: "sum", Inputs: []string{Input, "branch"}, Merge: Add}}, "sum")
}

type entry struct{ input, output, start, end int }

func (g Graph) plan(in int) (int, []parameter.Spec, []entry, error) {
	if in < 1 || len(g.nodes) == 0 {
		return 0, nil, nil, learning.ErrDimension
	}
	widths := map[string]int{Input: in}
	var specs []parameter.Spec
	var entries []entry
	for _, n := range g.nodes {
		if n.Name == "" || strings.Contains(n.Name, ".") || widths[n.Name] != 0 || len(n.Inputs) == 0 || n.Merge > Concat || n.Merge == Single && len(n.Inputs) != 1 {
			return 0, nil, nil, learning.ErrInvalidOption
		}
		width := 0
		for i, name := range n.Inputs {
			w := widths[name]
			if w == 0 {
				return 0, nil, nil, learning.ErrInvalidOption
			}
			if i == 0 {
				width = w
			} else if n.Merge == Add {
				if w != width {
					return 0, nil, nil, learning.ErrDimension
				}
			} else {
				if width > math.MaxInt-w {
					return 0, nil, nil, learning.ErrDimension
				}
				width += w
			}
		}
		out, start := width, len(specs)
		if n.Layer != nil {
			var p []parameter.Spec
			var e error
			out, p, e = n.Layer.Plan(width)
			if e != nil {
				return 0, nil, nil, e
			}
			if out < 1 {
				return 0, nil, nil, learning.ErrDimension
			}
			for _, s := range p {
				if s.Name == "" {
					return 0, nil, nil, learning.ErrInvalidOption
				}
				s.Name = n.Name + "." + s.Name
				specs = append(specs, s)
			}
		}
		widths[n.Name] = out
		entries = append(entries, entry{width, out, start, len(specs)})
	}
	if widths[g.output] == 0 || g.output == Input {
		return 0, nil, nil, learning.ErrInvalidOption
	}
	return widths[g.output], specs, entries, nil
}
func (g Graph) Plan(in int) (int, []parameter.Spec, error) { o, s, _, e := g.plan(in); return o, s, e }
func (g Graph) Forward(ctx context.Context, t *ad.Tape, x ad.Tensor, p []ad.Tensor, training bool) (ad.Tensor, error) {
	if e := t.Validate(ctx, x); e != nil {
		return ad.Tensor{}, e
	}
	_, spec, entries, e := g.plan(x.Cols())
	if e != nil {
		return ad.Tensor{}, e
	}
	if len(p) != len(spec) {
		return ad.Tensor{}, learning.ErrDimension
	}
	values := map[string]ad.Tensor{Input: x}
	for i, n := range g.nodes {
		z := values[n.Inputs[0]]
		for _, name := range n.Inputs[1:] {
			if n.Merge == Add {
				z, e = t.Add(ctx, z, values[name])
			} else {
				z, e = t.ConcatCols(ctx, z, values[name])
			}
			if e != nil {
				return ad.Tensor{}, e
			}
		}
		q := entries[i]
		if n.Layer != nil {
			z, e = n.Layer.Forward(ctx, t, z, p[q.start:q.end], training)
			if e != nil {
				return ad.Tensor{}, e
			}
		}
		if z.Rows() != x.Rows() || z.Cols() != q.output {
			return ad.Tensor{}, learning.ErrDimension
		}
		values[n.Name] = z
	}
	return values[g.output], nil
}

type boundGraph struct {
	Graph
	children []layer.Stateful
}

func (g Graph) Bind(ctx context.Context, e *compute.Execution, in int) (layer.Stateful, error) {
	_, _, entries, err := g.plan(in)
	if err != nil {
		return nil, err
	}
	b := &boundGraph{Graph: NewGraph(g.nodes, g.output)}
	for i, n := range b.nodes {
		if f, ok := n.Layer.(layer.Factory); ok {
			s, err := f.Bind(ctx, e, entries[i].input)
			if err != nil {
				return nil, errors.Join(err, b.Close())
			}
			if s == nil {
				return nil, errors.Join(learning.ErrInvalidOption, b.Close())
			}
			b.children = append(b.children, s)
			b.nodes[i].Layer = s
		} else if _, ok := n.Layer.(layer.Stateful); ok {
			return nil, errors.Join(learning.ErrInvalidOption, b.Close())
		}
	}
	return b, nil
}
func (b *boundGraph) State(ctx context.Context) ([]float64, error) {
	var out []float64
	for _, s := range b.children {
		v, e := s.State(ctx)
		if e != nil {
			return nil, e
		}
		out = append(out, float64(len(v)))
		out = append(out, v...)
	}
	return out, nil
}
func (b *boundGraph) split(data []float64) ([][]float64, error) {
	var result [][]float64
	for _, s := range b.children {
		if len(data) == 0 || math.IsNaN(data[0]) || data[0] < 0 || data[0] > float64(len(data)-1) || math.Trunc(data[0]) != data[0] {
			return nil, learning.ErrDimension
		}
		n := int(data[0])
		v := data[1 : 1+n]
		if e := s.ValidateState(v); e != nil {
			return nil, e
		}
		result = append(result, v)
		data = data[1+n:]
	}
	if len(data) != 0 {
		return nil, learning.ErrDimension
	}
	return result, nil
}
func (b *boundGraph) ValidateState(v []float64) error { _, e := b.split(v); return e }
func (b *boundGraph) RestoreState(ctx context.Context, v []float64) error {
	p, e := b.split(v)
	if e != nil {
		return e
	}
	for i, s := range b.children {
		if e = s.RestoreState(ctx, p[i]); e != nil {
			return e
		}
	}
	return nil
}
func (b *boundGraph) Close() error {
	var e error
	for _, s := range b.children {
		e = errors.Join(e, s.Close())
	}
	b.children = nil
	return e
}

var _ layer.Factory = Graph{}
