package accelerated

import (
	"context"
	"errors"
	"math"
	"testing"

	"go-toolkit/algo/numeric/ode"
	"go-toolkit/compute"
	"go-toolkit/compute/ops/vector"
)

func TestAsyncRHS(t *testing.T) {
	for _, gpu := range []bool{false, true} {
		name := "CPU"
		if gpu {
			name = "CUDA"
		}
		t.Run(name, func(t *testing.T) {
			ctx := context.Background()
			e := open(t, gpu)
			a := &arena{exec: e}
			t.Cleanup(func() { check(t, a.closeExcept(nil)) })
			y, err := allocVector[float64](ctx, a, 1024)
			check(t, err)
			initial := make([]float64, y.Len())
			for i := range initial {
				initial[i] = 1
			}
			check(t, write(ctx, y, initial))
			p := Problem{Start: 0, End: 1, Initial: y, AsyncRHS: func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
				return vector.Float64().CopyAsync(c, s, d, y)
			}}
			for _, method := range []ode.Method{ode.Euler, ode.RK4, ode.RK23, ode.RK45} {
				for _, adaptive := range []bool{false, true} {
					o := Options{Method: method, Step: .125, FinalOnly: true, Adaptive: adaptive, AbsTol: 1e-6, RelTol: 1e-5}
					got, err := Solve(ctx, e, p, o)
					check(t, err)
					want, err := ode.Solve(ctx, ode.Problem{Start: 0, End: 1, Initial: initial, RHS: func(_ context.Context, _ float64, y, d []float64) error { copy(d, y); return nil }}, o)
					check(t, err)
					data, err := got.Download(ctx)
					check(t, err)
					near(t, data, want.Y, 1e-9)
					if got.Stats.Accepted != want.Stats.Accepted || got.Stats.Rejected != want.Stats.Rejected {
						t.Fatalf("different step counts: %+v vs %+v", got.Stats, want.Stats)
					}
					if !adaptive && method == ode.RK45 && got.Stats.FunctionEvaluations != 49 {
						t.Fatalf("expected FSAL evaluations=49: %+v", got.Stats)
					}
					check(t, got.Close())
				}
			}
			t.Run("adaptive rejection and backward integration", func(t *testing.T) {
				reverse := p
				reverse.Start, reverse.End = 1, 0
				opt := Options{Method: ode.RK45, Step: 1, Adaptive: true, AbsTol: 1e-11, RelTol: 1e-10, FinalOnly: true}
				r, err := Solve(ctx, e, reverse, opt)
				check(t, err)
				defer func() { check(t, r.Close()) }()
				if r.Stats.Rejected == 0 {
					t.Fatal("expected at least one rejected trial")
				}
				data, err := r.Download(ctx)
				check(t, err)
				want := make([]float64, len(initial))
				for i := range want {
					want[i] = math.Exp(-1)
				}
				near(t, data, want, 1e-9)
			})
			t.Run("cancel after submission", func(t *testing.T) {
				cancelCtx, cancel := context.WithCancel(ctx)
				defer cancel()
				bad := p
				bad.AsyncRHS = func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
					if err := vector.Float64().CopyAsync(c, s, d, y); err != nil {
						return err
					}
					cancel()
					return nil
				}
				r, err := Solve(cancelCtx, e, bad, Options{Method: ode.RK45, Step: .125, FinalOnly: true})
				if !errors.Is(err, context.Canceled) || r == nil || r.T != 0 {
					t.Fatalf("expected cancellation with initial state: %v %v", r, err)
				}
				data, err := r.Download(ctx)
				check(t, err)
				near(t, data, initial, 0)
				check(t, r.Close())
			})
			t.Run("incomplete derivative", func(t *testing.T) {
				bad := p
				bad.AsyncRHS = func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
					x, err := y.Slice(0, 1)
					if err != nil {
						return err
					}
					z, err := d.Slice(0, 1)
					if err != nil {
						return err
					}
					return vector.Float64().CopyAsync(c, s, z, x)
				}
				r, err := Solve(ctx, e, bad, Options{Method: ode.RK45, Step: .125, FinalOnly: true})
				if !errors.Is(err, ode.ErrNonFinite) || r == nil || r.T != 0 {
					t.Fatalf("expected last accepted initial state: %v %v", r, err)
				}
				data, err := r.Download(ctx)
				check(t, err)
				near(t, data, initial, 0)
				check(t, r.Close())
			})
			t.Run("nonfinite derivative", func(t *testing.T) {
				bad := p
				bad.AsyncRHS = func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
					return vector.Float64().FillAsync(c, s, d, math.Inf(1))
				}
				r, err := Solve(ctx, e, bad, Options{Method: ode.RK45, Step: .125, FinalOnly: true})
				if !errors.Is(err, ode.ErrNonFinite) || r == nil || r.T != 0 {
					t.Fatalf("expected nonfinite failure: %v %v", r, err)
				}
				check(t, r.Close())
			})
			t.Run("callback failure drains", func(t *testing.T) {
				bad := p
				failure := errors.New("callback failed")
				bad.AsyncRHS = func(c context.Context, s *compute.Stream, _ float64, y, d vec) error {
					if err := vector.Float64().CopyAsync(c, s, d, y); err != nil {
						return err
					}
					return failure
				}
				r, err := Solve(ctx, e, bad, Options{Method: ode.RK45, Step: .125, Adaptive: true, FinalOnly: true})
				if !errors.Is(err, failure) || r == nil || r.T != 0 {
					t.Fatalf("expected callback failure, got %v %v", r, err)
				}
				check(t, r.Close())
			})
		})
	}
}
