package set

// New creates and returns a new empty Set instance.
func New[T comparable]() Interface[T] {
	s := newSet[T]()
	return s
}

func NewFromSlice[T comparable](items []T) Interface[T] {
	s := newSet[T]()
	for _, item := range items {
		s.Add(item)
	}
	return s
}
