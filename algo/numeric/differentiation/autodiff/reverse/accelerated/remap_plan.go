package accelerated

import (
	"context"
	"go-toolkit/algo/internal/resident"
	"go-toolkit/compute/view"
	"slices"
)

// The cache is bounded by an estimate of resident index bytes plus retained
// host mapping bytes. Oversized or colliding maps use per-generation memory.
const remapCacheLimit = 32 << 20

type remapKey struct {
	hash           uint64
	source, length int
	active         bool
}
type remapPlan struct {
	host                      []int32
	forward, offsets, reverse view.Vector[int32]
}

func (t *TapeOf[T]) planRemap(ctx context.Context, n int, indices []int32, active bool) (remapPlan, error) {
	h := uint64(14695981039346656037)
	for _, v := range indices {
		h = (h ^ uint64(uint32(v))) * 1099511628211
	}
	key := remapKey{h, n, len(indices), active}
	old, exists := t.plans[key]
	if exists && slices.Equal(old.host, indices) {
		return old, nil
	}
	cost := int64(len(indices)) * 8
	if active {
		cost += int64(n+1)*4 + int64(len(indices))*4
	}
	cache := !exists && cost <= int64(remapCacheLimit-t.planBytes)
	w := t.meta
	if cache {
		w = t.planW
	}
	var p remapPlan
	var err error
	p.forward, err = resident.Upload(ctx, w, indices)
	if err != nil {
		return p, err
	}
	if active {
		off := make([]int32, n+1)
		for _, j := range indices {
			if j >= 0 {
				off[int(j)+1]++
			}
		}
		for i := 1; i < len(off); i++ {
			off[i] += off[i-1]
		}
		reverse := make([]int32, max(1, int(off[n])))
		next := append([]int32(nil), off[:n]...)
		for i, j := range indices {
			if j >= 0 {
				reverse[next[j]] = int32(i)
				next[j]++
			}
		}
		p.offsets, err = resident.Upload(ctx, w, off)
		if err != nil {
			return p, err
		}
		p.reverse, err = resident.Upload(ctx, w, reverse)
		if err != nil {
			return p, err
		}
	}
	if cache {
		p.host = slices.Clone(indices)
		t.plans[key] = p
		t.planBytes += int(cost)
	}
	return p, nil
}
