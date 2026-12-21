package integration

import "math"

// Positive Kronrod abscissae, including the center. Gauss nodes are at
// indices 1,3,5,7. Constants are for the standard [-1,1] rule.
var xgk = [8]float64{
	.991455371120812639206854697526329, .949107912342758524526189684047851,
	.864864423359769072789712788640926, .741531185599394439863864773280788,
	.586087235467691130294144838258730, .405845151377397166906606412076961,
	.207784955007898467600689403773245, 0,
}
var wgk = [8]float64{
	.022935322010529224963732008058970, .063092092629978553290700663189204,
	.104790010322250183839876322541518, .140653259715525918745189590510238,
	.169004726639267902826583426598550, .190350578064785409913256402421014,
	.204432940075298892414161999234649, .209482141084727828012999174891714,
}
var wg = [4]float64{
	.129484966168869693270611432679082, .279705391489276667901467771423780,
	.381830050505118944950369775488975, .417959183673469387755102040816327,
}

func gk15(e *evaluator, a, b float64) (panel, error) {
	p := panel{a: a, b: b}
	center, half := mid(a, b), (b-a)*.5
	if center == a || center == b || half == 0 {
		return p, ErrRoundoff
	}
	f0, err := e.at(center)
	if err != nil {
		return p, err
	}
	// Scale samples by the half-width before summing to avoid avoidable
	// overflow when integrating a large function over a short interval.
	var l, r [7]float64
	fc := f0 * half
	g, k, absolute := compensated{}, compensated{}, compensated{}
	g.add(wg[3] * fc)
	k.add(wgk[7] * fc)
	absolute.add(wgk[7] * math.Abs(fc))
	for i := 0; i < 7; i++ {
		off := half * xgk[i]
		lo, hi := center-off, center+off
		if lo <= a || hi >= b || lo == hi {
			return p, ErrRoundoff
		}
		u, err := e.at(lo)
		if err != nil {
			return p, err
		}
		v, err := e.at(hi)
		if err != nil {
			return p, err
		}
		l[i], r[i] = u*half, v*half
		k.add(wgk[i] * l[i])
		k.add(wgk[i] * r[i])
		absolute.add(wgk[i] * math.Abs(l[i]))
		absolute.add(wgk[i] * math.Abs(r[i]))
		if i%2 == 1 {
			g.add(wg[i/2] * l[i])
			g.add(wg[i/2] * r[i])
		}
	}
	p.value = k.value()
	mean := p.value * .5
	var asc compensated
	asc.add(wgk[7] * math.Abs(fc-mean))
	for i := 0; i < 7; i++ {
		asc.add(wgk[i] * math.Abs(l[i]-mean))
		asc.add(wgk[i] * math.Abs(r[i]-mean))
	}
	p.err = math.Abs(p.value - g.value())
	dev := asc.value()
	if dev > 0 && p.err > 0 {
		p.err = dev * min(1, math.Pow(200*(p.err/dev), 1.5))
	}
	p.err = max(p.err, 50*(math.Nextafter(1, 2)-1)*absolute.value())
	if !finite(p.value) || !finite(p.err) {
		return p, ErrNonFinite
	}
	return p, nil
}
func simp(a, b, fa, fm, fb float64) float64 {
	h := (b - a) / 6
	return h*fa + (4*h)*fm + h*fb
}
func simpsonPanel(e *evaluator, a, b, fa, fm, fb float64) (panel, error) {
	p := panel{a: a, b: b, fa: fa, fm: fm, fb: fb}
	m := mid(a, b)
	q, t := mid(a, m), mid(m, b)
	if q == a || q == m || t == m || t == b {
		return p, ErrRoundoff
	}
	var err error
	if p.fq, err = e.at(q); err != nil {
		return p, err
	}
	if p.ft, err = e.at(t); err != nil {
		return p, err
	}
	coarse := simp(a, b, fa, fm, fb)
	fine := simp(a, m, fa, p.fq, fm) + simp(m, b, fm, p.ft, fb)
	correction := (fine - coarse) / 15
	p.value = fine + correction
	p.err = math.Abs(correction)
	if !finite(p.value) || !finite(p.err) {
		return p, ErrNonFinite
	}
	return p, nil
}
func firstPanel(e *evaluator, a, b float64, k rule) (panel, error) {
	if k == kronrod {
		return gk15(e, a, b)
	}
	fa, err := e.at(a)
	if err != nil {
		return panel{}, err
	}
	fm, err := e.at(mid(a, b))
	if err != nil {
		return panel{}, err
	}
	fb, err := e.at(b)
	if err != nil {
		return panel{}, err
	}
	return simpsonPanel(e, a, b, fa, fm, fb)
}
func splitPanel(e *evaluator, p panel, k rule) (panel, panel, error) {
	m := mid(p.a, p.b)
	var l, r panel
	var err error
	if k == kronrod {
		l, err = gk15(e, p.a, m)
		if err == nil {
			r, err = gk15(e, m, p.b)
		}
	} else {
		l, err = simpsonPanel(e, p.a, m, p.fa, p.fq, p.fm)
		if err == nil {
			r, err = simpsonPanel(e, m, p.b, p.fm, p.ft, p.fb)
		}
	}
	return l, r, err
}
