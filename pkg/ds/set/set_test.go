package set_test

import (
	"go-toolkit/pkg/ds/set"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestNewSet(t *testing.T) {
	t.Run("should create empty set", func(t *testing.T) {
		s := set.New[int]()
		assert.Equal(t, 0, s.Size())
	})
}

func TestAdd(t *testing.T) {
	t.Run("should add new element", func(t *testing.T) {
		s := set.New[string]()
		s.Add("test")
		assert.True(t, s.Contains("test"))
	})

	t.Run("should not add duplicate element", func(t *testing.T) {
		s := set.New[int]()
		s.Add(1)
		s.Add(1)
		assert.Equal(t, 1, s.Size())
	})
}

func TestContains(t *testing.T) {
	t.Run("should return true for existing element", func(t *testing.T) {
		s := set.New[string]()
		s.Add("exists")
		assert.True(t, s.Contains("exists"))
	})

	t.Run("should return false for non-existent element", func(t *testing.T) {
		s := set.New[float32]()
		assert.False(t, s.Contains(3.14))
	})
}

func TestRemove(t *testing.T) {
	t.Run("should remove existing element", func(t *testing.T) {
		s := set.New[int]()
		s.Add(42)
		removed := s.Remove(42)
		assert.True(t, removed)
		assert.False(t, s.Contains(42))
	})

	t.Run("should return false for non-existent element", func(t *testing.T) {
		s := set.New[string]()
		removed := s.Remove("missing")
		assert.False(t, removed)
	})
}

func TestSize(t *testing.T) {
	t.Run("should return correct size", func(t *testing.T) {
		s := set.New[int]()
		assert.Equal(t, 0, s.Size())

		s.Add(1)
		s.Add(2)
		assert.Equal(t, 2, s.Size())

		s.Remove(1)
		assert.Equal(t, 1, s.Size())
	})
}

func TestClear(t *testing.T) {
	t.Run("should remove all elements", func(t *testing.T) {
		s := set.New[string]()
		s.Add("a")
		s.Add("b")
		s.Clear()
		assert.Equal(t, 0, s.Size())
		assert.False(t, s.Contains("a"))
		assert.False(t, s.Contains("b"))
	})
}

func TestToSlice(t *testing.T) {
	t.Run("should return all elements", func(t *testing.T) {
		s := set.New[int]()
		s.Add(1)
		s.Add(2)
		s.Add(3)

		slice := s.ToSlice()
		assert.ElementsMatch(t, []int{1, 2, 3}, slice)
	})

	t.Run("should return empty slice for empty set", func(t *testing.T) {
		s := set.New[string]()
		assert.Empty(t, s.ToSlice())
	})
}

func TestUnion(t *testing.T) {
	t.Run("should combine two sets", func(t *testing.T) {
		s1 := set.New[int]()
		s1.Add(1)
		s1.Add(2)

		s2 := set.New[int]()
		s2.Add(2)
		s2.Add(3)

		union := s1.Union(s2)
		assert.ElementsMatch(t, []int{1, 2, 3}, union.ToSlice())
	})

	t.Run("with empty set", func(t *testing.T) {
		s1 := set.New[string]()
		s1.Add("a")

		s2 := set.New[string]()
		union := s1.Union(s2)
		assert.ElementsMatch(t, []string{"a"}, union.ToSlice())
	})
}

func TestIntersection(t *testing.T) {
	t.Run("should return common elements", func(t *testing.T) {
		s1 := set.New[int]()
		s1.Add(1)
		s1.Add(2)
		s1.Add(3)

		s2 := set.New[int]()
		s2.Add(2)
		s2.Add(3)
		s2.Add(4)

		intersection := s1.Intersection(s2)
		assert.ElementsMatch(t, []int{2, 3}, intersection.ToSlice())
	})

	t.Run("with no common elements", func(t *testing.T) {
		s1 := set.New[string]()
		s1.Add("a")

		s2 := set.New[string]()
		s2.Add("b")

		intersection := s1.Intersection(s2)
		assert.Empty(t, intersection.ToSlice())
	})
}

func TestDifference(t *testing.T) {
	t.Run("should return elements in first set only", func(t *testing.T) {
		s1 := set.New[int]()
		s1.Add(1)
		s1.Add(2)
		s1.Add(3)

		s2 := set.New[int]()
		s2.Add(2)
		s2.Add(4)

		diff := s1.Difference(s2)
		assert.ElementsMatch(t, []int{1, 3}, diff.ToSlice())
	})

	t.Run("with empty second set", func(t *testing.T) {
		s1 := set.New[string]()
		s1.Add("a")
		s1.Add("b")

		s2 := set.New[string]()
		diff := s1.Difference(s2)
		assert.ElementsMatch(t, []string{"a", "b"}, diff.ToSlice())
	})
}

func TestConcurrency(t *testing.T) {
	t.Run("concurrent add operations", func(t *testing.T) {
		s := set.New[int]()
		const workers = 100
		const perWorker = 100

		var wg sync.WaitGroup
		wg.Add(workers)

		for i := 0; i < workers; i++ {
			go func(offset int) {
				defer wg.Done()
				for j := 0; j < perWorker; j++ {
					s.Add(offset*perWorker + j)
				}
			}(i)
		}

		wg.Wait()
		assert.Equal(t, workers*perWorker, s.Size())
	})

	t.Run("concurrent add and remove", func(t *testing.T) {
		s := set.New[int]()
		const count = 1000

		var wg sync.WaitGroup
		wg.Add(2)

		// Add elements
		go func() {
			defer wg.Done()
			for i := 0; i < count; i++ {
				s.Add(i)
			}
		}()

		// Remove elements
		go func() {
			defer wg.Done()
			for i := 0; i < count; i++ {
				s.Remove(i)
			}
		}()

		wg.Wait()
		// Final size could be anywhere between 0 and count
		assert.True(t, s.Size() >= 0 && s.Size() <= count)
	})
}

func TestEdgeCases(t *testing.T) {
	t.Run("nil values", func(t *testing.T) {
		s := set.New[*int]()
		var nilInt *int = nil
		s.Add(nilInt)
		assert.True(t, s.Contains(nilInt))
		assert.True(t, s.Remove(nilInt))
		assert.False(t, s.Contains(nilInt))
	})

	t.Run("zero value elements", func(t *testing.T) {
		s := set.New[int]()
		s.Add(0)
		assert.True(t, s.Contains(0))
		assert.Equal(t, 1, s.Size())
	})
}

func BenchmarkSetOperations(b *testing.B) {
	b.Run("Add", func(b *testing.B) {
		s := set.New[int]()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			s.Add(i)
		}
	})

	b.Run("Contains", func(b *testing.B) {
		s := set.New[int]()
		for i := 0; i < 1000; i++ {
			s.Add(i)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			s.Contains(i % 1000)
		}
	})

	b.Run("Union", func(b *testing.B) {
		s1 := set.New[int]()
		s2 := set.New[int]()
		for i := 0; i < 1000; i++ {
			s1.Add(i)
			s2.Add(i + 500)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			s1.Union(s2)
		}
	})
}

func TestAcquire(t *testing.T) {
	t.Run("acquire existing element", func(t *testing.T) {
		s := set.New[int]()
		s.Add(1)
		s.Add(2)
		s.Add(3)

		// Acquire even number
		val, ok := s.Acquire(func(x int) bool {
			return x%2 == 0
		})

		assert.True(t, ok)
		assert.Equal(t, 2, val)
		assert.False(t, s.Contains(2), "element should be removed")
		assert.Equal(t, 2, s.Size(), "set size should be reduced")
	})

	t.Run("acquire non-existing element", func(t *testing.T) {
		s := set.New[string]()
		s.Add("apple")
		s.Add("banana")

		val, ok := s.Acquire(func(x string) bool {
			return x == "orange"
		})

		assert.False(t, ok)
		assert.Equal(t, "", val) // zero value for string
		assert.Equal(t, 2, s.Size(), "set size should remain unchanged")
	})

	t.Run("acquire from empty set", func(t *testing.T) {
		s := set.New[float64]()

		val, ok := s.Acquire(func(x float64) bool {
			return x > 0
		})

		assert.False(t, ok)
		assert.Equal(t, 0.0, val)
		assert.Equal(t, 0, s.Size())
	})

	t.Run("concurrent acquire", func(t *testing.T) {
		s := set.New[int]()
		for i := 0; i < 100; i++ {
			s.Add(i)
		}

		var wg sync.WaitGroup
		acquired := make(chan int, 100)

		// Simulate 10 concurrent consumers
		for i := 0; i < 10; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					val, ok := s.Acquire(func(x int) bool {
						return x < 50 // Only acquire numbers < 50
					})
					if !ok {
						return // No more items to acquire
					}
					acquired <- val
				}
			}()
		}

		wg.Wait()
		close(acquired)

		// Verify all acquired values
		unique := make(map[int]struct{})
		for val := range acquired {
			unique[val] = struct{}{}
		}

		assert.Equal(t, 50, len(unique), "should have acquired all numbers < 50")
		assert.Equal(t, 50, s.Size(), "remaining set should have 50 elements")
	})

	t.Run("acquire with complex condition", func(t *testing.T) {
		type person struct {
			name string
			age  int
		}
		s := set.New[person]()
		s.Add(person{"Alice", 25})
		s.Add(person{"Bob", 30})
		s.Add(person{"Charlie", 35})

		val, ok := s.Acquire(func(p person) bool {
			return p.age > 28 && p.name[0] == 'B'
		})

		assert.True(t, ok)
		assert.Equal(t, "Bob", val.name)
		assert.Equal(t, 30, val.age)
		assert.Equal(t, 2, s.Size())
	})

	t.Run("acquire with time-sensitive condition", func(t *testing.T) {
		s := set.New[time.Time]()
		now := time.Now()
		s.Add(now.Add(-time.Hour))
		s.Add(now)
		s.Add(now.Add(time.Hour))

		val, ok := s.Acquire(func(t time.Time) bool {
			return t.After(now.Add(-30 * time.Minute))
		})

		assert.True(t, ok)
		assert.True(t, val.After(now.Add(-30*time.Minute)))
		assert.Equal(t, 2, s.Size())
	})
}
