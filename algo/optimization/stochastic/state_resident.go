package stochastic

import (
	"context"
	"go-toolkit/algo/internal/resident"
)

// Restore uploads validated history into inactive moment buffers, then
// swaps them atomically at the host metadata level. A failed upload
// does not replace the previous optimizer history.
func (o *Resident) Restore(ctx context.Context, s State) error {
	if err := o.check(ctx); err != nil {
		return err
	}
	if err := o.ValidateState(s); err != nil {
		return err
	}
	if hasFirst(o.c) {
		if err := resident.Write(ctx, o.w, o.buf.mn, s.FirstMoment); err != nil {
			return err
		}
	}
	if hasSecond(o.c) {
		if err := resident.Write(ctx, o.w, o.buf.vn, s.SecondMoment); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	o.buf.commit()
	o.steps = s.Steps
	return nil
}
