#!/usr/bin/env python3
"""Compare native, compute-CPU/CUDA and eager PyTorch ODE solvers.

Run with a Python environment containing torch. Each workload uses the same
float64 problems, matched fixed-step methods, and finite-value checks in Go
and PyTorch. Operator assembly, initial transfers, warmup and final readback
are outside the timer.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

if __package__:
    from .ode_workloads import torch_additional_problem, torch_backward_euler, torch_rk4_reference
else:
    from ode_workloads import torch_additional_problem, torch_backward_euler, torch_rk4_reference

ROOT = Path(__file__).resolve().parents[1]
SIZES = (4, 4096, 65536)
STEP = 0.125
STEPS = 8
HEAT_STEP = 1 / 16
WORKLOADS = {
    "exponential": ("BenchmarkRK45Backends", STEP, "Exponential growth"),
    "heat_diffusion": ("BenchmarkRK45HeatDiffusion", HEAT_STEP, "2D heat diffusion"),
    "lorenz": ("BenchmarkRK45Lorenz", 1/128, "Lorenz system"),
    "reaction_diffusion": ("BenchmarkRK45ReactionDiffusion", 1/8, "Gray–Scott reaction diffusion"),
    "nbody": ("BenchmarkRK45NBody", 1/64, "Softened N-body gravity"),
    "robertson": ("BenchmarkBackwardEulerRobertson", 1/32, "Robertson stiff kinetics"),
}
WORKLOAD_SIZES = {
    "exponential": SIZES, "heat_diffusion": SIZES,
    "lorenz": (3,3072,49152), "reaction_diffusion": (32,8192,32768),
    "nbody": (32,256,1024), "robertson": (3,),
}
def workload_steps(workload):
    return 32 if workload == "robertson" else STEPS

def workload_tol(workload):
    return 5e-4 if workload == "robertson" else 5e-7

LABELS = {
    "Native": "Native Go",
    "ComputeCPU": "Compute CPU",
    "CUDA": "Compute NVIDIA",
    "ComputeCPUAsync": "Compute CPU async",
    "CUDAAsync": "Compute CUDA async",
    "TorchCPU": "PyTorch CPU",
    "TorchCUDA": "PyTorch NVIDIA",
}
COLORS = {
    "Native": "#1677b8",
    "ComputeCPU": "#7c3aed",
    "CUDA": "#16a34a",
    "ComputeCPUAsync": "#a855f7",
    "CUDAAsync": "#0891b2",
    "TorchCPU": "#ea580c",
    "TorchCUDA": "#be123c",
}
# Mirrors algo/numeric/ode/internal/scheme/tableau.go, Dormand–Prince 5(4).
# The low-order estimate is omitted for this fixed-step benchmark, as in Go.
A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
B = A[-1] + (0,)
def parse_go(output: str, workload="exponential") -> dict[tuple[int, str], list[float]]:
    name = WORKLOADS[workload][0]
    pattern = re.compile(
        rf"^{name}/N(\d+)/(Native|ComputeCPU|CUDA|ComputeCPUAsync|CUDAAsync)-\d+"
        r"\s+\d+\s+([0-9.]+)\s+ns/op", re.MULTILINE
    )
    samples: dict[tuple[int, str], list[float]] = {}
    for n, mode, ns in pattern.findall(output):
        samples.setdefault((int(n), mode), []).append(float(ns) / 1e6)
    return samples


def command(args: list[str], env=None) -> str:
    return subprocess.check_output(
        args, cwd=ROOT, env=env, text=True, stderr=subprocess.STDOUT
    ).strip()


def benchmark_go(args, env):
    cmd = [
        "go", "test", "./algo/numeric/ode/accelerated", "-run", "^$",
        "-bench", f"^{WORKLOADS[args.workload][0]}$", "-benchmem",
        f"-benchtime={args.seconds}s", f"-count={args.rounds}",
    ]
    print("Running Go benchmarks:", " ".join(cmd), flush=True)
    out = command(cmd, env)
    print(out, flush=True)
    data = parse_go(out, args.workload)
    sizes = WORKLOAD_SIZES[args.workload]
    required = ["Native", "ComputeCPU"]
    if args.workload != "robertson":
        required.append("ComputeCPUAsync")
    if args.require_cuda:
        required.append("CUDA")
        if args.workload != "robertson":
            required.append("CUDAAsync")
    for n in sizes:
        for mode in required:
            if len(data.get((n, mode), [])) != args.rounds:
                raise RuntimeError(f"Missing Go benchmark samples: N={n}, {mode}")
    # A CUDA skip may omit all CUDA samples. A partially measured series is
    # not a valid comparison and must not silently appear in the report.
    for mode in LABELS:
        if mode in ("TorchCPU", "TorchCUDA"):
            continue
        if any((n, mode) in data for n in sizes):
            if any(len(data.get((n, mode), [])) != args.rounds for n in sizes):
                raise RuntimeError(f"Incomplete Go benchmark series: {mode}")
    return data


def heat_problem(n):
    """Canonical CSR five-point Laplacian and exact semidiscrete solution."""
    m = math.isqrt(n)
    if m < 2 or m*m != n:
        raise ValueError("heat benchmark needs a square interior grid")
    offsets, indices, values, initial, expected = [0], [], [], [], []
    angle = math.pi / (2*(m+1))
    low = -8*math.sin(angle)**2
    high = -8*math.cos(angle)**2
    low_decay = math.exp(low*STEPS*HEAT_STEP)
    high_decay = math.exp(high*STEPS*HEAT_STEP)
    for r in range(m):
        for c in range(m):
            i = r*m+c
            row = []
            if r > 0:
                row.append((i-m, 1.0))
            if c > 0:
                row.append((i-1, 1.0))
            row.append((i, -4.0))
            if c+1 < m:
                row.append((i+1, 1.0))
            if r+1 < m:
                row.append((i+m, 1.0))
            for col, value in row:
                indices.append(col)
                values.append(value)
            offsets.append(len(indices))
            base = math.sin(math.pi*(r+1)/(m+1))*math.sin(math.pi*(c+1)/(m+1))
            fine = (-0.25 if (r+c)%2 else 0.25)*base
            initial.append(base+fine)
            expected.append(base*low_decay+fine*high_decay)
    return offsets, indices, values, initial, expected


def torch_problem(torch, n, dev, workload):
    if workload == "exponential":
        initial = torch.ones(n, dtype=torch.float64, device=dev)
        return initial, math.e, lambda y, d: d.copy_(y)
    if workload != "heat_diffusion":
        end = WORKLOADS[workload][1]*workload_steps(workload)
        return torch_additional_problem(torch,n,dev,workload,end)
    offsets, indices, values, initial, expected = heat_problem(n)
    matrix = torch.sparse_csr_tensor(
        torch.tensor(offsets, dtype=torch.int32, device=dev),
        torch.tensor(indices, dtype=torch.int32, device=dev),
        torch.tensor(values, dtype=torch.float64, device=dev),
        size=(n,n), device=dev, dtype=torch.float64,
    )
    return (torch.tensor(initial, dtype=torch.float64, device=dev),
            torch.tensor(expected, dtype=torch.float64, device=dev),
            lambda y, d: torch.mv(matrix, y, out=d))


def torch_solver(torch, initial, rhs=None, step=STEP):
    # Current, candidate, previous, stages, and RHS outputs match the
    # accelerated solver's allocation/rotation pattern. All tensors are
    # created on the initial tensor's device; no autograd graph is recorded.
    if rhs is None:
        rhs = lambda y, d: d.copy_(y)
    y = initial.clone()
    out, previous, stage = (torch.empty_like(y) for _ in range(3))
    k = [torch.empty_like(y) for _ in A]

    def finite(x):
        # Like compute.NormInf, a scalar reduction detects NaN/Inf, and
        # .item() makes the synchronization cost visible in CUDA timing.
        if not math.isfinite(torch.linalg.vector_norm(x, ord=math.inf).item()):
            raise ArithmeticError("nonfinite RK45 value")

    finite(y)
    for _ in range(STEPS):
        for i, weights in enumerate(A):
            stage.zero_()
            for j, a in enumerate(weights):
                if a:
                    stage.add_(k[j], alpha=step * a)
            stage.add_(y)
            finite(stage)
            k[i].fill_(math.nan)
            rhs(stage, k[i])
            finite(k[i])
        out.zero_()
        for i, b in enumerate(B):
            if b:
                out.add_(k[i], alpha=step * b)
        out.add_(y)
        finite(out)
        previous, y, out = y, out, previous
    return y


def torch_bench(torch, args):
    data = {}
    cuda = torch.cuda.is_available()
    if cuda:
        try:
            # is_available alone does not ensure the wheel contains code for
            # this GPU's compute capability. A real smoke operation must run.
            torch.ones(4, device="cuda", dtype=torch.float64).add_(1).sum().item()
            torch.cuda.synchronize()
        except Exception as exc:
            if args.require_cuda:
                raise RuntimeError(f"PyTorch CUDA smoke test failed: {exc}") from exc
            print(f"Skipping PyTorch CUDA: {exc}", file=sys.stderr)
            cuda = False
    if args.require_cuda and not cuda:
        raise RuntimeError("PyTorch CUDA is required but unavailable")

    for n in WORKLOAD_SIZES[args.workload]:
        reference = None
        for dev, label in (("cpu", "TorchCPU"), ("cuda", "TorchCUDA")):
            if dev == "cuda" and not cuda:
                continue
            with torch.inference_mode():
                initial, expected, rhs = torch_problem(torch, n, dev, args.workload)
                step = WORKLOADS[args.workload][1]
                steps = workload_steps(args.workload)
                if expected is None:
                    if reference is None:
                        # First device is CPU. Avoid parallel scheduling noise
                        # during the independent fine-step reference.
                        if dev != "cpu":
                            raise RuntimeError("CPU reference not constructed")
                        old_threads = torch.get_num_threads()
                        try:
                            torch.set_num_threads(1)
                            ref_steps = 256 if args.workload == "lorenz" else 128
                            reference = torch_rk4_reference(torch,initial,rhs,steps*step,ref_steps)
                        finally:
                            torch.set_num_threads(old_threads)
                    expected = reference.to(dev)
                def solve():
                    if args.workload == "robertson":
                        return torch_backward_euler(torch,initial,rhs,step,steps)
                    return torch_solver(torch,initial,rhs,step)
                warm = solve()
                max_error = (warm - expected).abs().max().item()
                if not math.isfinite(max_error) or max_error > workload_tol(args.workload):
                    raise RuntimeError(f"{label} incorrect {args.workload} result: {max_error}")
                if args.workload == "robertson" and (abs(warm.sum().item()-1)>1e-8 or warm.min().item()<0):
                    raise RuntimeError(f"{label} violated Robertson conservation or positivity")
                del warm
                if dev == "cuda":
                    torch.cuda.synchronize()
                samples = []
                for _ in range(args.rounds):
                    start = time.perf_counter_ns()
                    count = 0
                    while True:
                        result = solve()
                        # Synchronous completion equivalent to compute-backed
                        # Solve + Close. No numerical array is downloaded.
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        del result
                        count += 1
                        elapsed = time.perf_counter_ns() - start
                        if elapsed >= args.seconds * 1e9:
                            break
                    samples.append(elapsed / count / 1e6)
                data[n, label] = samples
                print(f"{label:16} N={n:<6} {statistics.median(samples):.6g} ms"
                      f" (max error {max_error:.2g})", flush=True)
    return data, cuda


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def build_report(samples, torch, cuda, args):
    gpu = None
    if cuda:
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "torch_cuda_arches": torch.cuda.get_arch_list(),
        }
        try:
            gpu["driver"] = command([
                "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
            ]).splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
    sizes = WORKLOAD_SIZES[args.workload]
    rows = []
    for n in sizes:
        for mode, label in LABELS.items():
            values = samples.get((n, mode))
            if values:
                rows.append(dict(size=n, backend=mode, label=label, samples_ms=values,
                                 median_ms=statistics.median(values),
                                 min_ms=min(values), max_ms=max(values)))
    w = args.workload
    name, step, title = WORKLOADS[w]
    steps = workload_steps(w)
    implicit = w == "robertson"
    spec = {
        "id": w, "title": title, "go_benchmark": name,
        "dtype": "float64", "interval": [0, steps*step], "step": step,
        "steps": steps, "stages": None if implicit else len(B), "sizes": list(sizes),
        "max_absolute_error_tolerance": workload_tol(w),
        "operator_assembly_in_timing": False,
        "history": False, "initial_upload_in_timing": False,
        "final_download_in_timing": False, "workspace_allocation_in_timing": True,
        "finite_checks": True, "torch_mode": "eager inference_mode",
        "async_compute": "not supported for implicit integration" if implicit else "deferred device finite checks; FSAL derivative reuse; same numerical method",
        "method": "Backward Euler (fixed step), damped Newton" if implicit else "Dormand–Prince RK45 (fixed step)",
    }
    if w == "exponential":
        spec.update(rhs="y' = y, y(0)=1 for every component",reference="exp(1)")
    elif w == "heat_diffusion":
        spec.update(
            rhs="y' = L y; five-point Laplacian in int32 CSR",
            reference="exact semidiscrete eigenmode evolution",
            boundary="homogeneous Dirichlet", time="dimensionless: diffusivity * t / grid_spacing^2",
            grid_sides=[math.isqrt(n) for n in sizes],
            nnz=[5*n-4*math.isqrt(n) for n in sizes],
            initial="sin(pi*x)*sin(pi*y) plus 0.25 times its checkerboard eigenmode",
            torch_operator="torch.mv(CSR, y, out=dy)",
        )
    elif w == "lorenz":
        spec.update(rhs="Lorenz 63, independent trajectories", reference="independent RK4, 256 fine steps",
                    trajectories=[n//3 for n in sizes],sigma=10,rho=28,beta=8/3)
    elif w == "reaction_diffusion":
        spec.update(rhs="Gray–Scott, periodic five-point CSR diffusion and local reactions",
                    reference="independent RK4, 128 fine steps",
                    grid_sides=[math.isqrt(n//2) for n in sizes],
                    initial="u=1,v=0 outside central square; u=0.5,v=0.25 inside",
                    du=.16,dv=.08,feed=.035,kill=.065,boundary="periodic")
    elif w == "nbody":
        spec.update(rhs="direct all-pairs equal-mass planar gravity", reference="exact rotating regular polygon",
                    bodies=[n//4 for n in sizes],softening=.1,total_mass=1,gravitational_constant=1,
                    compute_operator="GER + elementwise + GEMV; pairwise matrices",
                    torch_operator="broadcast differences + elementwise + GEMV; pairwise matrices")
    else:
        spec.update(rhs="Robertson three-species stiff kinetics", initial=[1,0,0],rates=[.04,1e4,3e7],
                    reference="independent RK4, 16384 fine steps",
                    abs_tol=1e-12,rel_tol=1e-8,newton_weighted_residual_tol=.01,
                    jacobian="analytic",mass_tolerance=1e-8)
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "workload": spec,
        "platform": platform.platform(),
        "cpu": cpu_model(), "cpu_threads": args.threads,
        "gpu": gpu, "go": command(["go", "version"]), "python": platform.python_version(),
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "rounds": args.rounds, "seconds_per_round_min": args.seconds,
        "results": rows,
    }


def svg(report):
    """Self-contained log-latency chart with exact median values below it."""
    rows = report["results"]
    workload = report.get("workload", {})
    title = workload.get("title", "Exponential growth")
    w = workload.get("id","exponential")
    sizes = workload.get("sizes",list(WORKLOAD_SIZES.get(w,SIZES)))
    method = "Backward Euler" if w=="robertson" else "RK45"
    steps = workload.get("steps",STEPS)
    lookup = {(r["size"], r["backend"]): r["median_ms"] for r in rows}
    present = [m for m in LABELS if all((n, m) in lookup for n in sizes)]
    lo = math.floor(math.log10(min(lookup.values())))
    hi = math.ceil(math.log10(max(lookup.values())))
    if lo == hi:
        hi += 1
    width, height = max(1000, 190 * len(present) + 60), 625
    left, top, plotw, ploth = 100, 145, width - 165, 285
    xs = [left + 45 + i * (plotw - 90) / (max(1,len(sizes) - 1)) for i in range(len(sizes))]
    if len(sizes)==1:
        xs=[left+plotw/2]
    y = lambda ms: top + ploth * (hi - math.log10(ms)) / (hi - lo)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{method} backend benchmark · {html.escape(title)}</title>',
        f'<desc id="description">Median elapsed time per {steps}-step float64 {method} solve by state size and backend, on a logarithmic time axis. Smaller is faster.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#192434">',
        f'<text x="45" y="46" font-size="27" font-weight="700">{method} · {html.escape(title)}</text>',
        f'<text x="45" y="72" font-size="14" fill="#526177">{steps} fixed steps · float64 · median of {report["rounds"]} rounds · lower is faster</text>',
        f'<text x="45" y="94" font-size="12" fill="#526177">{html.escape(report["cpu"])} · {html.escape((report["gpu"] or {}).get("name", "CPU only"))} · PyTorch {html.escape(report["torch"])}</text>',
    ]
    for i, mode in enumerate(present):
        x = 45 + i * 190
        out.append(f'<line x1="{x}" y1="117" x2="{x+25}" y2="117" stroke="{COLORS[mode]}" stroke-width="3"/>')
        out.append(f'<text x="{x+32}" y="121" font-size="12">{LABELS[mode]}</text>')
    for exp in range(lo, hi + 1):
        v = 10.0 ** exp
        yy = y(v)
        out.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+plotw}" y2="{yy:.1f}" stroke="#e1e6eb"/>')
        out.append(f'<text x="{left-10}" y="{yy+4:.1f}" font-size="12" text-anchor="end">{v:g} ms</text>')
    for i, n in enumerate(sizes):
        x = xs[i]
        if w in ("heat_diffusion","reaction_diffusion"):
            m=math.isqrt(n if w=="heat_diffusion" else n//2)
            label=f"{m} × {m} ({n:,})"
        elif w=="lorenz":
            label=f"{n//3:,} trajectories ({n:,})"
        elif w=="nbody":
            label=f"{n//4:,} bodies ({n:,})"
        else:
            label=f"{n:,}"
        out.append(f'<text x="{x:.1f}" y="{top+ploth+22}" text-anchor="middle" font-size="13">{label}</text>')
    out.append(f'<text x="{left+plotw/2}" y="{top+ploth+44}" text-anchor="middle" font-size="12" fill="#526177">Number of state components</text>')
    for mode in present:
        points = " ".join(f"{xs[i]:.1f},{y(lookup[n,mode]):.1f}" for i, n in enumerate(sizes))
        color = COLORS[mode]
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
        for i, n in enumerate(sizes):
            out.append(f'<circle cx="{xs[i]:.1f}" cy="{y(lookup[n,mode]):.1f}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>')
    out.append(f'<line x1="45" y1="490" x2="{width-45}" y2="490" stroke="#d8dee8"/>')
    out.append('<text x="45" y="510" font-size="13" font-weight="700">State count</text>')
    for j, mode in enumerate(present):
        x = 200 + j * (width-230) / max(1,len(present))
        out.append(f'<text x="{x}" y="510" text-anchor="middle" fill="{COLORS[mode]}" font-size="12" font-weight="700">{LABELS[mode]}</text>')
    for i, n in enumerate(sizes):
        yy = 535 + i * 22
        out.append(f'<text x="45" y="{yy}" font-size="13" font-weight="600">{n:,}</text>')
        for j, mode in enumerate(present):
            x = 200 + j * (width-230) / max(1,len(present))
            out.append(f'<text x="{x}" y="{yy}" text-anchor="middle" font-size="13">{lookup[n,mode]:.4g} ms</text>')
    out.append('<text x="45" y="608" font-size="11" fill="#526177">Log scale. Workspaces and finite checks included; input upload, warmup and final download excluded. Eager PyTorch, no autograd.</text>')
    out.append('</g></svg>')
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.15,
                        help="minimum benchmark time per round")
    parser.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0))
                        if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--workload", choices=(*WORKLOADS,"all"), default="heat_diffusion",
                        help="benchmark problem (default: heat_diffusion)")
    parser.add_argument("--output-dir", type=Path,
                        help="override benchmarks/ode/<workload>")
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("rounds, seconds and threads must be positive")
    env = os.environ.copy()
    env["GOMAXPROCS"] = str(args.threads)
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    if args.require_cuda:
        env.update(CUDA_REQUIRE_GPU="1", CUDA_REQUIRE_NUMERICAL_PTX="1")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    try:
        import torch
    except ImportError as exc:
        parser.error(f"PyTorch unavailable in {sys.executable}: {exc}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    selected = list(WORKLOADS) if args.workload == "all" else [args.workload]
    parent = args.output_dir
    for workload in selected:
        args.workload = workload
        args.output_dir = ((parent / workload if len(selected)>1 else parent)
                           if parent is not None else ROOT / "benchmarks" / "ode" / workload)
        samples = benchmark_go(args, env)
        pt_samples, cuda = torch_bench(torch, args)
        samples.update(pt_samples)
        report = build_report(samples, torch, cuda, args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "results.svg").write_text(svg(report))
        print(f"Saved results.json and results.svg in {args.output_dir}", flush=True)



if __name__ == "__main__":
    main()
