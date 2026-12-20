// Package rule defines scalar local derivative rules for first-order AD.
// Mathematical domain violations follow IEEE floating-point behavior.
package rule

import "math"

type Unary uint8

const (
	Neg Unary = iota
	Square
	Exp
	Log
	Sqrt
	Sin
	Cos
	Tanh
	Sigmoid
	ReLU
	Softplus
	Abs
	Pow
)

type Binary uint8

const (
	Add Binary = iota
	Sub
	Mul
	Div
)

// EvalUnary returns f(x) and df/dx. Pow uses parameter as a constant exponent.
// At zero, ReLU and Abs use the subgradient zero.
func EvalUnary(op Unary, x, parameter float64) (value, derivative float64) {
	switch op {
	case Neg:
		return -x, -1
	case Square:
		return x * x, 2 * x
	case Exp:
		y := math.Exp(x)
		return y, y
	case Log:
		return math.Log(x), 1 / x
	case Sqrt:
		y := math.Sqrt(x)
		return y, .5 / y
	case Sin:
		return math.Sin(x), math.Cos(x)
	case Cos:
		return math.Cos(x), -math.Sin(x)
	case Tanh:
		y := math.Tanh(x)
		return y, 1 - y*y
	case Sigmoid:
		y := sigmoid(x)
		return y, y * (1 - y)
	case ReLU:
		if math.IsNaN(x) {
			return x, x
		}
		if x > 0 {
			return x, 1
		}
		return 0, 0
	case Softplus:
		return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x))), sigmoid(x)
	case Abs:
		if math.IsNaN(x) {
			return x, x
		}
		if x > 0 {
			return x, 1
		}
		if x < 0 {
			return -x, -1
		}
		return 0, 0
	case Pow:
		if parameter == 0 {
			return 1, 0
		}
		if parameter == 1 {
			return x, 1
		}
		return math.Pow(x, parameter), parameter * math.Pow(x, parameter-1)
	default:
		return math.NaN(), math.NaN()
	}
}
func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	t := math.Exp(x)
	return t / (1 + t)
}

// EvalBinary returns f(x,y) and its two partial derivatives.
func EvalBinary(op Binary, x, y float64) (value, dx, dy float64) {
	switch op {
	case Add:
		return x + y, 1, 1
	case Sub:
		return x - y, 1, -1
	case Mul:
		return x * y, y, x
	case Div:
		z := x / y
		return z, 1 / y, -z / y
	default:
		return math.NaN(), math.NaN(), math.NaN()
	}
}
