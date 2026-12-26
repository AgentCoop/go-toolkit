package statistics

import (
	"math"
	"testing"
)

func TestMoments(t *testing.T) {
	var a, b, all Moments
	for i, v := range []float64{1, 2, 3, 4, 5, 6} {
		if err := all.Add(v); err != nil {
			t.Fatal(err)
		}
		if i < 2 {
			if err := a.Add(v); err != nil {
				t.Fatal(err)
			}
		} else {
			if err := b.Add(v); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	if a.Count() != 6 || a.Mean() != 3.5 || math.Abs(a.SampleVariance()-3.5) > 1e-14 || math.Abs(a.PopulationVariance()-35./12) > 1e-14 {
		t.Fatal(a.Snapshot())
	}
	if a.Snapshot() != all.Snapshot() {
		t.Fatal(a.Snapshot(), all.Snapshot())
	}
	before := a.Snapshot()
	if err := a.Add(math.NaN()); err == nil || a.Snapshot() != before {
		t.Fatal(err)
	}
	copy, err := RestoreMoments(before)
	if err != nil || copy.Snapshot() != before {
		t.Fatal(err)
	}
	if _, err := RestoreMoments(MomentState{Count: 2, M2: -1}); err == nil {
		t.Fatal("accepted invalid moments")
	}
}
