package slice

import (
	"fmt"
	"math"
	"reflect"
	"strconv"
)

// Convert converts elements to O, returning the first error with its index.
// Supports assignable values (including interfaces), nil for nilable targets,
// checked real numeric conversions, formatting to string, and parsing strings
// into decimal integers, floats or booleans. Integer conversions reject
// overflow and fractional/non-finite floats. Float rounding is allowed, but
// finite-to-infinite overflow is rejected. For other transformations use MapErr.
func Convert[I, O any](in []I) ([]O, error) {
	target := reflect.TypeFor[O]()
	return MapErr(in, func(v I) (O, error) {
		var zero O
		x, err := convertValue(reflect.ValueOf(v), target)
		if err != nil {
			return zero, err
		}
		if x.Kind() == reflect.Interface && x.IsNil() {
			return zero, nil
		}
		return x.Interface().(O), nil
	})
}

func convertValue(src reflect.Value, target reflect.Type) (reflect.Value, error) {
	if !src.IsValid() {
		switch target.Kind() {
		case reflect.Interface, reflect.Pointer, reflect.Slice, reflect.Map, reflect.Chan, reflect.Func, reflect.UnsafePointer:
			return reflect.Zero(target), nil
		}
		return reflect.Value{}, fmt.Errorf("cannot convert nil to %v", target)
	}
	if src.Type().AssignableTo(target) {
		return src, nil
	}
	out := reflect.New(target).Elem()
	if target.Kind() == reflect.String {
		out.SetString(fmt.Sprint(src.Interface()))
		return out, nil
	}
	if src.Kind() == reflect.String {
		s := src.String()
		switch target.Kind() {
		case reflect.Bool:
			v, err := strconv.ParseBool(s)
			if err != nil {
				return reflect.Value{}, err
			}
			out.SetBool(v)
			return out, nil
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			v, err := strconv.ParseInt(s, 10, target.Bits())
			if err != nil {
				return reflect.Value{}, err
			}
			out.SetInt(v)
			return out, nil
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			v, err := strconv.ParseUint(s, 10, target.Bits())
			if err != nil {
				return reflect.Value{}, err
			}
			out.SetUint(v)
			return out, nil
		case reflect.Float32, reflect.Float64:
			v, err := strconv.ParseFloat(s, target.Bits())
			if err != nil {
				return reflect.Value{}, err
			}
			out.SetFloat(v)
			return out, nil
		}
	}
	if src.Kind() == reflect.Bool && target.Kind() == reflect.Bool {
		out.SetBool(src.Bool())
		return out, nil
	}
	fail := func() (reflect.Value, error) {
		return reflect.Value{}, fmt.Errorf("cannot convert %v (%v) to %v without overflow or invalid conversion", src, src.Type(), target)
	}
	switch target.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		var n int64
		switch src.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			n = src.Int()
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			u := src.Uint()
			if u > math.MaxInt64 {
				return fail()
			}
			n = int64(u)
		case reflect.Float32, reflect.Float64:
			f := src.Float()
			limit := math.Ldexp(1, target.Bits()-1)
			if math.IsNaN(f) || math.Trunc(f) != f || f < -limit || f >= limit {
				return fail()
			}
			n = int64(f)
		default:
			return fail()
		}
		if out.OverflowInt(n) {
			return fail()
		}
		out.SetInt(n)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		var n uint64
		switch src.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			i := src.Int()
			if i < 0 {
				return fail()
			}
			n = uint64(i)
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			n = src.Uint()
		case reflect.Float32, reflect.Float64:
			f := src.Float()
			limit := math.Ldexp(1, target.Bits())
			if math.IsNaN(f) || math.Trunc(f) != f || f < 0 || f >= limit {
				return fail()
			}
			n = uint64(f)
		default:
			return fail()
		}
		if out.OverflowUint(n) {
			return fail()
		}
		out.SetUint(n)
	case reflect.Float32, reflect.Float64:
		var n float64
		switch src.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			n = float64(src.Int())
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			n = float64(src.Uint())
		case reflect.Float32, reflect.Float64:
			n = src.Float()
		default:
			return fail()
		}
		if !math.IsNaN(n) && !math.IsInf(n, 0) && out.OverflowFloat(n) {
			return fail()
		}
		out.SetFloat(n)
	default:
		return fail()
	}
	return out, nil
}
