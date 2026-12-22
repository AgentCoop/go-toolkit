package uid

import "math/rand/v2"

// A randomized balanced search tree of disjoint free intervals, indexed by
// their lower endpoint. Subtree cardinalities enable uniform rank selection.
type interval struct {
	lo, hi, priority, count uint64
	left, right             *interval
}

func cardinality(n *interval) uint64 {
	if n == nil {
		return 0
	}
	return n.count
}

func (n *interval) update() {
	n.count = n.hi - n.lo + 1 + cardinality(n.left) + cardinality(n.right)
}

func newInterval(lo, hi uint64) *interval {
	return &interval{lo: lo, hi: hi, priority: rand.Uint64(), count: hi - lo + 1}
}

func rotateRight(n *interval) *interval {
	l := n.left
	n.left = l.right
	l.right = n
	n.update()
	l.update()
	return l
}

func rotateLeft(n *interval) *interval {
	r := n.right
	n.right = r.left
	r.left = n
	n.update()
	r.update()
	return r
}

func insert(n, x *interval) *interval {
	if n == nil {
		return x
	}
	if x.lo < n.lo {
		n.left = insert(n.left, x)
		if n.left.priority < n.priority {
			return rotateRight(n)
		}
	} else {
		n.right = insert(n.right, x)
		if n.right.priority < n.priority {
			return rotateLeft(n)
		}
	}
	n.update()
	return n
}

func merge(a, b *interval) *interval {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	if a.priority < b.priority {
		a.right = merge(a.right, b)
		a.update()
		return a
	}
	b.left = merge(a, b.left)
	b.update()
	return b
}

func remove(n *interval, lo uint64) *interval {
	if n == nil {
		return nil
	}
	if lo == n.lo {
		return merge(n.left, n.right)
	}
	if lo < n.lo {
		n.left = remove(n.left, lo)
	} else {
		n.right = remove(n.right, lo)
	}
	n.update()
	return n
}

func containing(n *interval, id uint64) *interval {
	for n != nil {
		if id < n.lo {
			n = n.left
		} else if id > n.hi {
			n = n.right
		} else {
			return n
		}
	}
	return nil
}

// take removes an available offset; the caller must establish availability.
func take(root *interval, id uint64) *interval {
	n := containing(root, id)
	lo, hi := n.lo, n.hi
	root = remove(root, lo)
	if lo < id {
		root = insert(root, newInterval(lo, id-1))
	}
	if id < hi {
		root = insert(root, newInterval(id+1, hi))
	}
	return root
}

// put returns a previously unavailable offset and coalesces adjacent ranges.
func put(root *interval, id uint64) *interval {
	var prev, next *interval
	for n := root; n != nil; {
		if id < n.lo {
			next = n
			n = n.left
		} else {
			prev = n
			n = n.right
		}
	}
	lo, hi := id, id
	if prev != nil && prev.hi+1 == id {
		lo = prev.lo
		root = remove(root, prev.lo)
	}
	if next != nil && next.lo == id+1 {
		hi = next.hi
		root = remove(root, next.lo)
	}
	return insert(root, newInterval(lo, hi))
}

func byRank(n *interval, rank uint64) uint64 {
	for {
		left := cardinality(n.left)
		if rank < left {
			n = n.left
			continue
		}
		rank -= left
		span := n.hi - n.lo + 1
		if rank < span {
			return n.lo + rank
		}
		rank -= span
		n = n.right
	}
}

// atOrAfter returns the first available offset at or after cursor.
func atOrAfter(n *interval, cursor uint64) (uint64, bool) {
	var candidate uint64
	var found bool
	for n != nil {
		if cursor < n.lo {
			candidate, found = n.lo, true
			n = n.left
		} else if cursor > n.hi {
			n = n.right
		} else {
			return cursor, true
		}
	}
	return candidate, found
}
