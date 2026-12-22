package uid

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"time"
)

// UUID is a comparable 128-bit identifier, stored in network byte order.
type UUID struct{ Hi, Lo uint64 }

var ErrInvalidUUID = errors.New("uid: invalid UUID")
var ErrTimestampRange = errors.New("uid: UUIDv7 timestamp out of range")

func UUIDFromBytes(b [16]byte) UUID {
	return UUID{binary.BigEndian.Uint64(b[:8]), binary.BigEndian.Uint64(b[8:])}
}

func (u UUID) ToBytes() [16]byte {
	var b [16]byte
	binary.BigEndian.PutUint64(b[:8], u.Hi)
	binary.BigEndian.PutUint64(b[8:], u.Lo)
	return b
}

// NewUUIDv4 returns a cryptographically random RFC 9562 UUID.
func NewUUIDv4() (UUID, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return UUID{}, err
	}
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	return UUIDFromBytes(b), nil
}

// NewUUIDv7 encodes a Unix millisecond timestamp followed by random bits.
// It sorts chronologically between milliseconds, not within a millisecond.
func NewUUIDv7(at time.Time) (UUID, error) {
	const limit = int64(1) << 48
	if at.Before(time.UnixMilli(0)) || !at.Before(time.UnixMilli(limit)) {
		return UUID{}, ErrTimestampRange
	}
	ms := uint64(at.UnixMilli())
	u, err := NewUUIDv4()
	if err != nil {
		return UUID{}, err
	}
	u.Hi = ms<<16 | 0x7000 | (u.Hi & 0xfff)
	return u, nil
}

// TimestampedConstructor is the compatibility convenience constructor.
// It generates a UUIDv7 at the current time and panics on generation failure.
type TimestampedConstructor struct{}

func (TimestampedConstructor) New() UUID {
	u, err := NewUUIDv7(time.Now())
	if err != nil {
		panic(err)
	}
	return u
}

func (u UUID) IsZero() bool       { return u.Hi == 0 && u.Lo == 0 }
func (u UUID) Version() uint8     { return uint8(u.Hi>>12) & 0xf }
func (u UUID) IsRFCVariant() bool { return u.Lo>>62 == 2 }
func (u UUID) Timestamp() (time.Time, bool) {
	if u.Version() != 7 || !u.IsRFCVariant() {
		return time.Time{}, false
	}
	return time.UnixMilli(int64(u.Hi >> 16)).UTC(), true
}

// Cmp compares UUIDs in unsigned lexicographic byte order.
func (u UUID) Cmp(v UUID) int {
	if u.Hi < v.Hi || (u.Hi == v.Hi && u.Lo < v.Lo) {
		return -1
	}
	if u == v {
		return 0
	}
	return 1
}

// SetMSBMask modifies the high word. It may invalidate UUID version/timestamp.
func (u *UUID) SetMSBMask(v uint64) { u.Hi |= v }

// HasMSBMask reports whether any requested bit is set (legacy semantics).
func (u UUID) HasMSBMask(v uint64) bool    { return u.Hi&v != 0 }
func (u UUID) HasAllMSBMask(v uint64) bool { return u.Hi&v == v }

// Hex returns a fixed-width 32-character representation.
func (u UUID) Hex() string { b := u.ToBytes(); return hex.EncodeToString(b[:]) }

// String returns the canonical hyphenated representation.
func (u UUID) String() string {
	s := u.Hex()
	return s[:8] + "-" + s[8:12] + "-" + s[12:16] + "-" + s[16:20] + "-" + s[20:]
}

// ParseUUID accepts canonical hyphenated or compact 32-digit hex UUIDs.
func ParseUUID(s string) (UUID, error) {
	if len(s) == 36 {
		if s[8] != '-' || s[13] != '-' || s[18] != '-' || s[23] != '-' {
			return UUID{}, ErrInvalidUUID
		}
		s = s[:8] + s[9:13] + s[14:18] + s[19:23] + s[24:]
	}
	if len(s) != 32 {
		return UUID{}, ErrInvalidUUID
	}
	var b [16]byte
	if _, err := hex.Decode(b[:], []byte(s)); err != nil {
		return UUID{}, ErrInvalidUUID
	}
	return UUIDFromBytes(b), nil
}

func (u UUID) MarshalText() ([]byte, error) { return []byte(u.String()), nil }
func (u *UUID) UnmarshalText(b []byte) error {
	v, err := ParseUUID(string(b))
	if err == nil {
		*u = v
	}
	return err
}
func (u UUID) MarshalBinary() ([]byte, error) { b := u.ToBytes(); return b[:], nil }
func (u *UUID) UnmarshalBinary(b []byte) error {
	if len(b) != 16 {
		return ErrInvalidUUID
	}
	*u = UUIDFromBytes([16]byte(b))
	return nil
}
