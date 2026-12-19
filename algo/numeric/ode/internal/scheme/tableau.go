package scheme

type Tableau struct {
	C      []float64
	A      [][]float64
	B, Low []float64
}
type Spec struct {
	Order int
	Table *Tableau
}

var methods = map[Method]Spec{
	Euler:    {1, &Tableau{C: []float64{0}, A: [][]float64{nil}, B: []float64{1}}},
	Heun:     {2, &Tableau{C: []float64{0, 1}, A: [][]float64{nil, {1}}, B: []float64{.5, .5}}},
	Midpoint: {2, &Tableau{C: []float64{0, .5}, A: [][]float64{nil, {.5}}, B: []float64{0, 1}}},
	RK3:      {3, &Tableau{C: []float64{0, .5, 1}, A: [][]float64{nil, {.5}, {-1, 2}}, B: []float64{1. / 6, 2. / 3, 1. / 6}}},
	RK4:      {4, &Tableau{C: []float64{0, .5, .5, 1}, A: [][]float64{nil, {.5}, {0, .5}, {0, 0, 1}}, B: []float64{1. / 6, 1. / 3, 1. / 3, 1. / 6}}},
	RK23: {3, &Tableau{
		C: []float64{0, .5, .75, 1}, A: [][]float64{nil, {.5}, {0, .75}, {2. / 9, 1. / 3, 4. / 9}},
		B: []float64{2. / 9, 1. / 3, 4. / 9, 0}, Low: []float64{7. / 24, .25, 1. / 3, .125},
	}},
	RK45: {5, &Tableau{
		C: []float64{0, 1. / 5, 3. / 10, 4. / 5, 8. / 9, 1, 1},
		A: [][]float64{nil, {1. / 5}, {3. / 40, 9. / 40}, {44. / 45, -56. / 15, 32. / 9},
			{19372. / 6561, -25360. / 2187, 64448. / 6561, -212. / 729},
			{9017. / 3168, -355. / 33, 46732. / 5247, 49. / 176, -5103. / 18656},
			{35. / 384, 0, 500. / 1113, 125. / 192, -2187. / 6784, 11. / 84}},
		B:   []float64{35. / 384, 0, 500. / 1113, 125. / 192, -2187. / 6784, 11. / 84, 0},
		Low: []float64{5179. / 57600, 0, 7571. / 16695, 393. / 640, -92097. / 339200, 187. / 2100, 1. / 40},
	}},
	BackwardEuler: {1, nil}, Trapezoidal: {2, nil}, ImplicitMidpoint: {2, nil}, BDF2: {2, nil},
}

// Lookup returns the immutable integration formula for a method.
func Lookup(m Method) (Spec, bool) { s, ok := methods[m]; return s, ok }
