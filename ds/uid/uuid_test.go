package uid_test

import (
	"encoding/json"
	"errors"
	"testing"
	"time"

	"go-toolkit/ds/uid"
)

func TestUUIDv4(t *testing.T) {
	seen := make(map[uid.UUID]bool)
	for i := 0; i < 1000; i++ {
		u, e := uid.NewUUIDv4()
		if e != nil || u.IsZero() || u.Version() != 4 || !u.IsRFCVariant() || seen[u] {
			t.Fatal(u, e)
		}
		seen[u] = true
		if _, ok := u.Timestamp(); ok {
			t.Fatal("v4 has timestamp")
		}
		for _, s := range []string{u.String(), u.Hex()} {
			v, e := uid.ParseUUID(s)
			if e != nil || v != u {
				t.Fatal(v, e)
			}
		}
		if uid.UUIDFromBytes(u.ToBytes()) != u {
			t.Fatal("binary conversion")
		}
	}
}

func TestUUIDv7(t *testing.T) {
	// RFC 9562 Appendix A.6 example.
	u, e := uid.ParseUUID("017f22e2-79b0-7cc3-98c4-dc0c0c07398f")
	if e != nil || u.Version() != 7 || !u.IsRFCVariant() {
		t.Fatal(u, e)
	}
	at, ok := u.Timestamp()
	if !ok || at.UnixMilli() != 1645557742000 {
		t.Fatal(at)
	}
	first, e := uid.NewUUIDv7(at)
	second, e2 := uid.NewUUIDv7(at.Add(time.Millisecond))
	if e != nil || e2 != nil || first.Cmp(second) >= 0 {
		t.Fatal(first, second, e, e2)
	}
	for _, ms := range []int64{0, (1 << 48) - 1} {
		v, e := uid.NewUUIDv7(time.UnixMilli(ms))
		stamp, ok := v.Timestamp()
		if e != nil || !ok || stamp.UnixMilli() != ms {
			t.Fatal(v, stamp, e)
		}
	}
	for _, ms := range []int64{-1, 1 << 48} {
		if _, e := uid.NewUUIDv7(time.UnixMilli(ms)); !errors.Is(e, uid.ErrTimestampRange) {
			t.Fatal(e)
		}
	}
	now := uid.TimestampedConstructor{}.New()
	ts, ok := now.Timestamp()
	if !ok || time.Since(ts) > time.Second {
		t.Fatal(ts)
	}
}

func TestUUIDEncoding(t *testing.T) {
	u := uid.UUID{Hi: 0x1234, Lo: 0xff}
	if u.String() != "00000000-0000-1234-0000-0000000000ff" {
		t.Fatal(u.String())
	}
	b, e := json.Marshal(u)
	var v uid.UUID
	if e != nil || json.Unmarshal(b, &v) != nil || v != u {
		t.Fatal(string(b), v, e)
	}
	raw, e := u.MarshalBinary()
	if e != nil || v.UnmarshalBinary(raw) != nil || v != u {
		t.Fatal("binary")
	}
	for _, s := range []string{"", "123", "00000000-0000-1234-0000-0000000000fg", "000000000000-1234-0000-0000000000ff-"} {
		if e := v.UnmarshalText([]byte(s)); !errors.Is(e, uid.ErrInvalidUUID) || v != u {
			t.Fatal("invalid text", s, e)
		}
	}
	if e := v.UnmarshalBinary([]byte{1}); !errors.Is(e, uid.ErrInvalidUUID) || v != u {
		t.Fatal("invalid binary")
	}
	var z uid.UUID
	z.SetMSBMask(3)
	if !z.HasMSBMask(5) || z.HasAllMSBMask(5) || !z.HasAllMSBMask(3) {
		t.Fatal("mask")
	}
}
