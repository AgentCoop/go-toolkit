"""Additional physical ODE workloads; all tensors stay on the selected device."""
from __future__ import annotations

import math


def lorenz_initial(n):
    m = n // 3
    return ([1 + .1*(i % 17)/16 for i in range(m)] +
            [1 + .1*(i % 11)/10 for i in range(m)] +
            [1 + .1*(i % 7)/6 for i in range(m)])


def periodic_laplacian(m):
    if m < 4:
        raise ValueError("periodic reaction diffusion needs at least four cells per axis")
    offsets, indices, values = [0], [], []
    for r in range(m):
        for c in range(m):
            i = r*m+c
            row = sorted((((r-1) % m)*m+c, r*m+(c-1) % m, i,
                          r*m+(c+1) % m, ((r+1) % m)*m+c))
            indices.extend(row)
            values.extend(-4.0 if j == i else 1.0 for j in row)
            offsets.append(len(indices))
    return offsets, indices, values


def reaction_initial(m):
    u, v = [1.0]*(m*m), [0.0]*(m*m)
    for r in range(m//4, 3*m//4):
        for c in range(m//4, 3*m//4):
            u[r*m+c], v[r*m+c] = .5, .25
    return u+v


def nbody_initial_reference(n, end):
    m = n//4
    mass, eps = 1/m, .1
    omega2 = 0.0
    for j in range(1, m):
        a = 1-math.cos(2*math.pi*j/m)
        omega2 += mass*a/(2*a+eps*eps)**1.5
    omega = math.sqrt(omega2)

    def state(t):
        theta = [2*math.pi*i/m+omega*t for i in range(m)]
        x, y = [math.cos(a) for a in theta], [math.sin(a) for a in theta]
        return x+y+[-omega*v for v in y]+[omega*v for v in x]
    return state(0), state(end)


def robertson_reference():
    # Independent finely stepped scalar RK4, stable at this step size.
    def rhs(v):
        a, b, d = .04*v[0], 1e4*v[1]*v[2], 3e7*v[1]*v[1]
        return [-a+b, a-b-d, d]

    y, h = [1., 0., 0.], 1/16384
    for _ in range(16384):
        a = rhs(y)
        b = rhs([x+h*k/2 for x, k in zip(y, a)])
        c = rhs([x+h*k/2 for x, k in zip(y, b)])
        d = rhs([x+h*k for x, k in zip(y, c)])
        y = [x+h*(p+2*q+2*r+s)/6 for x,p,q,r,s in zip(y,a,b,c,d)]
    return y


def torch_additional_problem(torch, n, dev, workload, end):
    def tensor(data):
        return torch.tensor(data, device=dev, dtype=torch.float64)

    if workload == "lorenz":
        m = n//3
        initial = tensor(lorenz_initial(n))
        tmp = torch.empty(m, device=dev, dtype=torch.float64)
        def rhs(y, d):
            x, v, z = y.split(m)
            dx, dy, dz = d.split(m)
            torch.sub(v, x, out=dx)
            dx.mul_(10)
            torch.neg(z, out=tmp)
            tmp.add_(28)
            torch.mul(x, tmp, out=dy)
            dy.sub_(v)
            torch.mul(x, v, out=dz)
            dz.add_(z, alpha=-8/3)
        return initial, None, rhs

    if workload == "reaction_diffusion":
        m = math.isqrt(n//2)
        cells = m*m
        off, idx, val = periodic_laplacian(m)
        a = torch.sparse_csr_tensor(
            torch.tensor(off, dtype=torch.int32, device=dev),
            torch.tensor(idx, dtype=torch.int32, device=dev),
            tensor(val), size=(cells,cells), device=dev, dtype=torch.float64)
        initial = tensor(reaction_initial(m))
        uvv = torch.empty(cells, device=dev, dtype=torch.float64)
        def rhs(y, d):
            u, v = y.split(cells)
            du, dv = d.split(cells)
            torch.mul(u, v, out=uvv)
            uvv.mul_(v)
            torch.mv(a, u, out=du)
            torch.mv(a, v, out=dv)
            du.mul_(.16).sub_(uvv).add_(u, alpha=-.035).add_(.035)
            dv.mul_(.08).add_(uvv).add_(v, alpha=-.1)
        return initial, None, rhs

    if workload == "nbody":
        m = n//4
        initial, expected = nbody_initial_reference(n, end)
        dx, dy, r2, tmp = [torch.empty((m,m), device=dev, dtype=torch.float64) for _ in range(4)]
        ones = torch.ones(m, device=dev, dtype=torch.float64)
        def rhs(y, d):
            x, v, vx, vy = y.split(m)
            px, py, ax, ay = d.split(m)
            px.copy_(vx)
            py.copy_(vy)
            torch.sub(x[None,:], x[:,None], out=dx)
            torch.sub(v[None,:], v[:,None], out=dy)
            torch.mul(dx, dx, out=r2)
            torch.mul(dy, dy, out=tmp)
            r2.add_(tmp).add_(.1*.1).pow_(-1.5)
            dx.mul_(r2)
            dy.mul_(r2)
            torch.mv(dx, ones, out=ax)
            torch.mv(dy, ones, out=ay)
            ax.mul_(1/m)
            ay.mul_(1/m)
        return tensor(initial), tensor(expected), rhs

    if workload == "robertson":
        initial, expected = tensor([1,0,0]), tensor(robertson_reference())
        def rhs(y, d):
            a, b, c = .04*y[0], 1e4*y[1]*y[2], 3e7*y[1]*y[1]
            d[0], d[1], d[2] = -a+b, a-b-c, c
        return initial, expected, rhs
    raise ValueError(f"unknown workload: {workload}")


def torch_rk4_reference(torch, initial, rhs, end, steps):
    """Finer independent integrator, run outside benchmark timing on CPU."""
    y = initial.clone()
    k1, k2, k3, k4, tmp = [torch.empty_like(y) for _ in range(5)]
    h = end/steps
    for _ in range(steps):
        rhs(y, k1)
        tmp.copy_(y).add_(k1, alpha=h/2)
        rhs(tmp, k2)
        tmp.copy_(y).add_(k2, alpha=h/2)
        rhs(tmp, k3)
        tmp.copy_(y).add_(k3, alpha=h)
        rhs(tmp, k4)
        y.add_(k1, alpha=h/6).add_(k2, alpha=h/3).add_(k3, alpha=h/3).add_(k4, alpha=h/6)
    return y


def torch_backward_euler(torch, initial, rhs, step, steps):
    """Robertson: damped Newton, analytic Jacobian, matched Go tolerances."""
    y = initial.clone()
    derivative = torch.empty_like(y)
    jac = torch.empty((3,3), dtype=y.dtype, device=y.device)
    eye = torch.eye(3, dtype=y.dtype, device=y.device)
    atol, rtol, tolerance = 1e-12, 1e-8, .01
    def residual(z, old):
        if not math.isfinite(torch.linalg.vector_norm(z, ord=math.inf).item()):
            raise ArithmeticError("nonfinite Robertson state")
        derivative.fill_(math.nan)
        rhs(z, derivative)
        r = (z-old)-step*derivative
        norm = (r.abs()/(atol+rtol*torch.maximum(old.abs(),z.abs()))).max().item()
        return r, norm
    for _ in range(steps):
        old = y
        z = old.clone()
        r, norm = residual(z, old)
        if not math.isfinite(norm):
            raise ArithmeticError("nonfinite Robertson residual")
        iteration = 0
        while norm > tolerance or (norm > 0 and iteration < 1):
            if iteration >= 20:
                raise ArithmeticError("Robertson Newton iteration limit")
            b, c, d = 1e4*z[1], 1e4*z[2], 6e7*z[1]
            jac.zero_()
            jac[0,0],jac[0,1],jac[0,2] = -.04,c,b
            jac[1,0],jac[1,1],jac[1,2] = .04,-c-d,-b
            jac[2,1] = d
            delta = torch.linalg.solve(eye-step*jac,-r)
            accepted = False
            for backtrack in range(9):
                lam = .5**backtrack
                trial = z+lam*delta
                next_r, next_norm = residual(trial,old)
                if math.isfinite(next_norm) and (next_norm <= tolerance or next_norm < norm*(1-1e-4*lam)):
                    z,r,norm = trial,next_r,next_norm
                    accepted = True
                    break
            if not accepted:
                raise ArithmeticError("Robertson Newton line search failed")
            iteration += 1
        y = z
    return y
