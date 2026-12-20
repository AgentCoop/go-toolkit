package text

import (
	"context"
	"errors"
	"go-toolkit/algo/learning"
	"math"
	"reflect"
	"slices"
	"testing"
)

func TestVectorizer(t *testing.T) {
	ctx := context.Background()
	if got := Tokenize("FREE! Café 123 https://example.com/a?x=3 www.example.com"); !slices.Equal(got, []string{"free", "café", "<num>", "<url>", "<url>"}) {
		t.Fatal(got)
	}
	v, err := Fit(ctx, []string{"free free prize", "meeting today", "free meeting"}, Options{Bigrams: true, MinDocumentFrequency: 1})
	if err != nil {
		t.Fatal(err)
	}
	s := v.Snapshot()
	if !slices.Equal(s.Terms[:2], []string{"free", "meeting"}) {
		t.Fatal(s.Terms)
	}
	x, err := v.Transform(ctx, []string{"FREE free unknown", "unknown only"}, Counts)
	if err != nil {
		t.Fatal(err)
	}
	if x.At(0, 0) != 2 || x.At(0, 1) != 0 {
		t.Fatal(x.Data())
	}
	for _, a := range x.Row(1) {
		if a != 0 {
			t.Fatal(x.Row(1))
		}
	}
	y, err := v.Transform(ctx, []string{"free free"}, TFIDF)
	if err != nil {
		t.Fatal(err)
	}
	var ss float64
	for _, a := range y.Row(0) {
		ss += a * a
	}
	if math.Abs(ss-1) > 1e-12 {
		t.Fatal(ss)
	}
	r, err := Restore(s)
	if err != nil {
		t.Fatal(err)
	}
	z, err := r.Transform(ctx, []string{"free free"}, TFIDF)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(z.Data(), y.Data()) {
		t.Fatal(z.Data(), y.Data())
	}
	s.Terms[0] = "corrupted"
	if r.Snapshot().Terms[0] != "free" || v.Snapshot().Terms[0] != "free" {
		t.Fatal("snapshot alias")
	}
	s = r.Snapshot()
	s.Terms[1] = s.Terms[0]
	if _, err = Restore(s); !errors.Is(err, learning.ErrInvalidOption) {
		t.Fatal(err)
	}
	_, err = Fit(ctx, []string{"a", "b"}, Options{MinDocumentFrequency: 2})
	if !errors.Is(err, learning.ErrDimension) {
		t.Fatal(err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = v.Transform(cancelled, []string{"free"}, Counts)
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestDeterministicVocabulary(t *testing.T) {
	ctx := context.Background()
	o := Options{MaxFeatures: 2}
	a, err := Fit(ctx, []string{"z y", "x"}, o)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Fit(ctx, []string{"x", "y z"}, o)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a.Snapshot(), b.Snapshot()) || !slices.Equal(a.Snapshot().Terms, []string{"x", "y"}) {
		t.Fatal(a.Snapshot(), b.Snapshot())
	}
}
