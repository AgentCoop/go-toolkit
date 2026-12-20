package bitwise

// GrayEncode converts an unsigned word to its binary-reflected Gray code.
func GrayEncode[T Word](x T) T { return x ^ (x >> 1) }

// GrayDecode inverts GrayEncode using parallel prefix XOR in
// O(log Width[T]()) time.
func GrayDecode[T Word](gray T) T {
	for shift := 1; shift < Width[T](); shift <<= 1 {
		gray ^= gray >> shift
	}
	return gray
}

// spread2 inserts a zero between each bit of x using fixed masks.
func spread2(x uint32) uint64 {
	v := uint64(x)
	v = (v | v<<16) & 0x0000ffff0000ffff
	v = (v | v<<8) & 0x00ff00ff00ff00ff
	v = (v | v<<4) & 0x0f0f0f0f0f0f0f0f
	v = (v | v<<2) & 0x3333333333333333
	return (v | v<<1) & 0x5555555555555555
}

func compact2(v uint64) uint32 {
	v &= 0x5555555555555555
	v = (v | v>>1) & 0x3333333333333333
	v = (v | v>>2) & 0x0f0f0f0f0f0f0f0f
	v = (v | v>>4) & 0x00ff00ff00ff00ff
	v = (v | v>>8) & 0x0000ffff0000ffff
	return uint32((v | v>>16) & 0x00000000ffffffff)
}

// MortonEncode2D interleaves x into even bits and y into odd bits of a
// 64-bit Morton (Z-order) code. It preserves all 32 bits of each coordinate.
func MortonEncode2D(x, y uint32) uint64 { return spread2(x) | spread2(y)<<1 }

// MortonDecode2D inverts MortonEncode2D.
func MortonDecode2D(code uint64) (x, y uint32) {
	return compact2(code), compact2(code >> 1)
}

const morton3Mask uint64 = 0x1249249249249249

func spread3(x uint32) uint64 {
	v := uint64(x)
	v = (v | v<<32) & 0x001f00000000ffff
	v = (v | v<<16) & 0x001f0000ff0000ff
	v = (v | v<<8) & 0x100f00f00f00f00f
	v = (v | v<<4) & 0x10c30c30c30c30c3
	return (v | v<<2) & morton3Mask
}

func compact3(v uint64) uint32 {
	v &= morton3Mask
	v = (v | v>>2) & 0x10c30c30c30c30c3
	v = (v | v>>4) & 0x100f00f00f00f00f
	v = (v | v>>8) & 0x001f0000ff0000ff
	v = (v | v>>16) & 0x001f00000000ffff
	return uint32((v | v>>32) & 0x1fffff)
}

// MortonEncode3D interleaves three unsigned 21-bit coordinates into a 63-bit
// Morton code, with x in bits 0,3,..., y in bits 1,4,..., and z in bits 2,5,...
// Coordinates outside that range are rejected with zero, false.
func MortonEncode3D(x, y, z uint32) (code uint64, ok bool) {
	if (x|y|z)>>21 != 0 {
		return 0, false
	}
	return spread3(x) | spread3(y)<<1 | spread3(z)<<2, true
}

// MortonDecode3D inverts MortonEncode3D. A code with bit 63 set is rejected.
func MortonDecode3D(code uint64) (x, y, z uint32, ok bool) {
	if code>>63 != 0 {
		return 0, 0, 0, false
	}
	return compact3(code), compact3(code >> 1), compact3(code >> 2), true
}
