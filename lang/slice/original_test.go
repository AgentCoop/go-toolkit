package slice_test

import (
	"github.com/stretchr/testify/assert"
	"go-toolkit/lang/slice"
	"strings"
	"testing"
)

func TestNewParser(t *testing.T) {
	t.Run("basic parsing", func(t *testing.T) {
		p := slice.NewParser("a:b:c", ":")
		assert.Equal(t, []string{"a", "b", "c"}, p.Values())
		assert.Equal(t, "a:b:c", p.String())
	})

	t.Run("empty delimiter panics", func(t *testing.T) {
		assert.Panics(t, func() {
			slice.NewParser("a,b,c", "")
		})
	})

	t.Run("with splitN option", func(t *testing.T) {
		p := slice.NewParser("a:b:c", ":", slice.ParserOptions{}.WithSplitN(2))
		assert.Equal(t, []string{"a", "b:c"}, p.Values())
	})
}

func TestParserMethods(t *testing.T) {
	p := slice.NewParser("one:two:three", ":")

	t.Run("Values()", func(t *testing.T) {
		assert.Equal(t, []string{"one", "two", "three"}, p.Values())
	})

	t.Run("String()", func(t *testing.T) {
		assert.Equal(t, "one:two:three", p.String())
	})

	t.Run("Len()", func(t *testing.T) {
		assert.Equal(t, 3, p.Len())
	})

	t.Run("At()", func(t *testing.T) {
		val, err := p.At(1)
		assert.NoError(t, err)
		assert.Equal(t, "two", val)

		_, err = p.At(3)
		assert.Error(t, err)
	})

	t.Run("Contains()", func(t *testing.T) {
		assert.True(t, p.Contains("two"))
		assert.False(t, p.Contains("four"))
	})

	t.Run("Join()", func(t *testing.T) {
		assert.Equal(t, "one:two:three", p.Join())
	})
}

func TestAdd(t *testing.T) {
	p := slice.NewParser("a:b", ":")
	p.Add("c")

	t.Run("adds value to slice", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c"}, p.Values())
	})

	t.Run("Join reflects added value", func(t *testing.T) {
		assert.Equal(t, "a:b:c", p.Join())
	})
}

func TestMap(t *testing.T) {
	p := slice.NewParser("a:b:c", ":")
	mapped := p.Map(strings.ToUpper)

	t.Run("applies function to all values", func(t *testing.T) {
		assert.Equal(t, []string{"A", "B", "C"}, mapped.Values())
	})

	t.Run("original unchanged", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b", "c"}, p.Values())
	})
}

func TestFilter(t *testing.T) {
	p := slice.NewParser("apple:banana:cherry", ":")
	filtered := p.Filter(func(s string) bool {
		return len(s) > 5
	})

	t.Run("filters values", func(t *testing.T) {
		assert.Equal(t, []string{"banana", "cherry"}, filtered.Values())
	})

	t.Run("original unchanged", func(t *testing.T) {
		assert.Equal(t, []string{"apple", "banana", "cherry"}, p.Values())
	})
}

func TestEdgeCases(t *testing.T) {
	t.Run("empty input", func(t *testing.T) {
		p := slice.NewParser("", ":")
		assert.Equal(t, []string{""}, p.Values())
		assert.Equal(t, 1, p.Len())
	})

	t.Run("single value", func(t *testing.T) {
		p := slice.NewParser("single", ":")
		assert.Equal(t, []string{"single"}, p.Values())
		assert.True(t, p.Contains("single"))
	})

	t.Run("Add to empty", func(t *testing.T) {
		p := slice.NewParser("", ":")
		p.Add("first")
		assert.Equal(t, []string{"", "first"}, p.Values())
	})
}

func TestImmutableOperations(t *testing.T) {
	original := slice.NewParser("a:b:c", ":")
	mapped := original.Map(strings.ToUpper)
	filtered := original.Filter(func(s string) bool { return s != "b" })

	t.Run("Map creates new instance", func(t *testing.T) {
		assert.NotSame(t, original, mapped)
		assert.Equal(t, "a:b:c", original.Join())
		assert.Equal(t, "A:B:C", mapped.Join())
	})

	t.Run("Filter creates new instance", func(t *testing.T) {
		assert.NotSame(t, original, filtered)
		assert.Equal(t, "a:b:c", original.Join())
		assert.Equal(t, "a:c", filtered.Join())
	})
}

func TestInsertAfter(t *testing.T) {
	t.Run("insert in middle of slice", func(t *testing.T) {
		original := []int{1, 2, 3, 4}
		result := slice.InsertAfter(original, 99, 1)

		assert.Equal(t, []int{1, 2, 99, 3, 4}, result)
		assert.Equal(t, 4, len(original)) // original unchanged
		assert.Equal(t, 5, len(result))
	})

	t.Run("insert at beginning", func(t *testing.T) {
		original := []string{"a", "b", "c"}
		result := slice.InsertAfter(original, "x", 0)

		assert.Equal(t, []string{"a", "x", "b", "c"}, result)
	})

	t.Run("insert at end", func(t *testing.T) {
		original := []float64{1.1, 2.2, 3.3}
		result := slice.InsertAfter(original, 4.4, len(original)-1)

		assert.Equal(t, []float64{1.1, 2.2, 3.3, 4.4}, result)
	})

	t.Run("insert after last element (using index >= len-1)", func(t *testing.T) {
		original := []bool{true, false}
		result := slice.InsertAfter(original, true, 1)  // exact last index
		result2 := slice.InsertAfter(original, true, 5) // out of bounds

		assert.Equal(t, []bool{true, false, true}, result)
		assert.Equal(t, result, result2) // both cases should append
	})

	t.Run("insert into empty slice", func(t *testing.T) {
		original := []int{}
		result := slice.InsertAfter(original, 42, 0)

		assert.Equal(t, []int{42}, result)
	})

	t.Run("insert into single-element slice", func(t *testing.T) {
		original := []string{"alone"}
		result := slice.InsertAfter(original, "new", 0)

		assert.Equal(t, []string{"alone", "new"}, result)
	})

	t.Run("insert at negative index (appends)", func(t *testing.T) {
		original := []int{1, 2, 3}
		result := slice.InsertAfter(original, 4, -1)

		assert.Equal(t, []int{1, 2, 3, 4}, result)
	})

	t.Run("verify no side effects on original slice", func(t *testing.T) {
		original := []int{10, 20, 30}
		originalCopy := make([]int, len(original))
		copy(originalCopy, original)

		result := slice.InsertAfter(original, 25, 1)

		assert.Equal(t, []int{10, 20, 25, 30}, result)
		assert.Equal(t, originalCopy, original) // original unchanged
	})

	t.Run("generic type test with struct", func(t *testing.T) {
		type person struct {
			name string
			age  int
		}
		people := []person{
			{"Alice", 30},
			{"Bob", 25},
		}
		newPerson := person{"Charlie", 40}

		result := slice.InsertAfter(people, newPerson, 0)

		assert.Equal(t, []person{
			{"Alice", 30},
			{"Charlie", 40},
			{"Bob", 25},
		}, result)
	})
}
