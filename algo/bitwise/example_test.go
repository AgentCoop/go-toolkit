package bitwise_test

import (
	"fmt"
	"go-toolkit/algo/bitwise"
)

func ExampleExtract() {
	// Read a 3-bit field starting at bit 4.
	field, ok := bitwise.Extract(uint8(0b10110110), 4, 3)
	fmt.Printf("%03b %t\n", field, ok)
	// Output: 011 true
}

func ExampleCombinationMasks() {
	combinations, ok := bitwise.CombinationMasks[uint8](4, 2)
	if !ok {
		return
	}
	for mask := range combinations {
		fmt.Printf("%04b\n", mask)
	}
	// Output:
	// 0011
	// 0101
	// 0110
	// 1001
	// 1010
	// 1100
}
