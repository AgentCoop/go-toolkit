package ode_test

import (
	"context"
	"fmt"

	"go-toolkit/algo/numeric/ode"
)

func ExampleSolve() {
	const tau = 1e-3
	result, err := ode.Solve(context.Background(), ode.Problem{
		Start: 0, End: tau, Initial: []float64{0},
		RHS: func(_ context.Context, _ float64, y, dy []float64) error { dy[0] = (1 - y[0]) / tau; return nil },
	}, ode.Options{Method: ode.RK45, Adaptive: true, AbsTol: 1e-12, RelTol: 1e-10})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.6f V\n", result.Y[0])
	// Output:
	// 0.632121 V
}
