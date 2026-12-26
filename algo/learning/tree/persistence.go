package tree

import (
	"go-toolkit/algo/learning"
	"go-toolkit/algo/learning/internal/check"
	"go-toolkit/algo/learning/internal/modelio"
)

type nodeState struct {
	Feature     int
	Threshold   float64
	Left, Right int
	Value       float64
	Probs       []float64
}
type treeState struct {
	Features int
	Nodes    []nodeState
	Classes  []int
}

func pack(t topology, c []int) treeState {
	s := treeState{Features: t.features, Classes: c, Nodes: make([]nodeState, len(t.nodes))}
	for i, n := range t.nodes {
		s.Nodes[i] = nodeState{n.feature, n.threshold, n.left, n.right, n.value, n.probs}
	}
	return s
}
func unpack(s treeState, classification bool) (topology, error) {
	if s.Features < 1 || len(s.Nodes) == 0 || (classification && !modelio.Classes(s.Classes)) || (!classification && len(s.Classes) != 0) {
		return topology{}, learning.ErrInvalidOption
	}
	t := topology{features: s.Features, nodes: make([]node, len(s.Nodes))}
	seen := make([]bool, len(s.Nodes))
	type visit struct{ i, depth int }
	stack := []visit{{0, 0}}
	count := 0
	for len(stack) > 0 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		i := v.i
		if i < 0 || i >= len(seen) || seen[i] {
			return topology{}, learning.ErrInvalidOption
		}
		seen[i] = true
		count++
		t.depth = max(t.depth, v.depth)
		n := s.Nodes[i]
		if !check.Finite(n.Threshold) || !check.Finite(n.Value) || n.Feature < -1 || n.Feature >= s.Features {
			return topology{}, learning.ErrInvalidOption
		}
		if n.Feature == -1 {
			if classification && !modelio.Probabilities(n.Probs, len(s.Classes)) {
				return topology{}, learning.ErrInvalidOption
			}
		} else {
			stack = append(stack, visit{n.Left, v.depth + 1}, visit{n.Right, v.depth + 1})
		}
		t.nodes[i] = node{n.Feature, n.Threshold, n.Left, n.Right, n.Value, n.Probs}
	}
	if count != len(seen) {
		return topology{}, learning.ErrInvalidOption
	}
	return t, nil
}
func (m *Classifier) FeatureCount() int {
	if m == nil {
		return 0
	}
	return m.tree.features
}
func (m *Regressor) FeatureCount() int {
	if m == nil {
		return 0
	}
	return m.tree.features
}
func (m *Classifier) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.tree.nodes) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("tree.classifier", pack(m.tree, m.classes))
}
func (m *Classifier) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s treeState
	if err := modelio.Decode(b, "tree.classifier", &s); err != nil {
		return err
	}
	t, err := unpack(s, true)
	if err != nil {
		return err
	}
	*m = Classifier{t, s.Classes}
	return nil
}
func (m *Regressor) MarshalBinary() ([]byte, error) {
	if m == nil || len(m.tree.nodes) == 0 {
		return nil, learning.ErrNotFitted
	}
	return modelio.Encode("tree.regressor", pack(m.tree, nil))
}
func (m *Regressor) UnmarshalBinary(b []byte) error {
	if m == nil {
		return learning.ErrInvalidOption
	}
	var s treeState
	if err := modelio.Decode(b, "tree.regressor", &s); err != nil {
		return err
	}
	t, err := unpack(s, false)
	if err != nil {
		return err
	}
	*m = Regressor{t}
	return nil
}
