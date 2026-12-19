#!/usr/bin/env python3
"""Compare the native, compute-CPU/CUDA and eager PyTorch RK45 solvers.

Run with a Python environment containing torch. Go and PyTorch evaluate the
same float64 ODE y'=y, from t=0 to t=1 in eight fixed DP5(4) steps, with
identical state dimensions and finite-value checks. No history is stored;
initial transfers, module warmup and final readback are outside the timer.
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

ROOT = Path(__file__).resolve().parents[1]
SIZES = (4, 4096, 65536)
STEP = 0.125
STEPS = 8
LABELS = {
    "Native": "Native Go",
    "ComputeCPU": "Compute CPU",
    "CUDA": "Compute NVIDIA",
    "TorchCPU": "PyTorch CPU",
    "TorchCUDA": "PyTorch NVIDIA",
}
COLORS = {
    "Native": "#1677b8",
    "ComputeCPU": "#7c3aed",
    "CUDA": "#16a34a",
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
GO_PATTERN = re.compile(
    r"^BenchmarkRK45Backends/N(\d+)/(Native|ComputeCPU|CUDA)-\d+"
    r"\s+\d+\s+([0-9.]+)\s+ns/op", re.MULTILINE
)


def parse_go(output: str) -> dict[tuple[int, str], list[float]]:
    samples: dict[tuple[int, str], list[float]] = {}
    for n, mode, ns in GO_PATTERN.findall(output):
        samples.setdefault((int(n), mode), []).append(float(ns) / 1e6)
    return samples


def command(args: list[str], env=None) -> str:
    return subprocess.check_output(
        args, cwd=ROOT, env=env, text=True, stderr=subprocess.STDOUT
    ).strip()


def benchmark_go(args, env):
    cmd = [
        "go", "test", "./algo/numeric/ode/accelerated", "-run", "^$",
        "-bench", "^BenchmarkRK45Backends$", "-benchmem",
        f"-benchtime={args.seconds}s", f"-count={args.rounds}",
    ]
    print("Running Go benchmarks:", " ".join(cmd), flush=True)
    out = command(cmd, env)
    print(out, flush=True)
    data = parse_go(out)
    required = ("Native", "ComputeCPU", "CUDA") if args.require_cuda else (
        "Native", "ComputeCPU"
    )
    for n in SIZES:
        for mode in required:
            if len(data.get((n, mode), [])) != args.rounds:
                raise RuntimeError(f"Missing Go benchmark samples: N={n}, {mode}")
    # A CUDA skip may omit all CUDA samples. A partially measured series is
    # not a valid comparison and must not silently appear in the report.
    for mode in LABELS:
        if mode in ("TorchCPU", "TorchCUDA"):
            continue
        if any((n, mode) in data for n in SIZES):
            if any(len(data.get((n, mode), [])) != args.rounds for n in SIZES):
                raise RuntimeError(f"Incomplete Go benchmark series: {mode}")
    return data


def torch_solver(torch, initial):
    # Current, candidate, previous, stages, and RHS outputs match the
    # accelerated solver's allocation/rotation pattern. All tensors are
    # created on the initial tensor's device; no autograd graph is recorded.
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
                    stage.add_(k[j], alpha=STEP * a)
            stage.add_(y)
            finite(stage)
            k[i].fill_(math.nan)
            k[i].copy_(stage)  # f(t,y) = y
            finite(k[i])
        out.zero_()
        for i, b in enumerate(B):
            if b:
                out.add_(k[i], alpha=STEP * b)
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

    for n in SIZES:
        for dev, label in (("cpu", "TorchCPU"), ("cuda", "TorchCUDA")):
            if dev == "cuda" and not cuda:
                continue
            with torch.inference_mode():
                initial = torch.ones(n, dtype=torch.float64, device=dev)
                warm = torch_solver(torch, initial)
                max_error = (warm - math.e).abs().max().item()
                if max_error > 5e-7:
                    raise RuntimeError(f"{label} incorrect RK45 result: {max_error}")
                del warm
                if dev == "cuda":
                    torch.cuda.synchronize()
                samples = []
                for _ in range(args.rounds):
                    start = time.perf_counter_ns()
                    count = 0
                    while True:
                        result = torch_solver(torch, initial)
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
    rows = []
    for n in SIZES:
        for mode, label in LABELS.items():
            values = samples.get((n, mode))
            if values:
                rows.append(dict(size=n, backend=mode, label=label, samples_ms=values,
                                 median_ms=statistics.median(values),
                                 min_ms=min(values), max_ms=max(values)))
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "workload": {
            "method": "Dormand–Prince RK45 (fixed step)",
            "rhs": "y' = y, y(0)=1 for every component",
            "dtype": "float64", "interval": [0, 1], "step": STEP,
            "steps": STEPS, "stages": len(B), "sizes": list(SIZES),
            "history": False, "initial_upload_in_timing": False,
            "final_download_in_timing": False, "workspace_allocation_in_timing": True,
            "finite_checks": True, "torch_mode": "eager inference_mode",
        },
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
    lookup = {(r["size"], r["backend"]): r["median_ms"] for r in rows}
    present = [m for m in LABELS if all((n, m) in lookup for n in SIZES)]
    lo = math.floor(math.log10(min(lookup.values())))
    hi = math.ceil(math.log10(max(lookup.values())))
    if lo == hi:
        hi += 1
    width, height = 1000, 625
    left, top, plotw, ploth = 100, 145, 835, 285
    xs = [left + 45 + i * (plotw - 90) / (len(SIZES) - 1) for i in range(len(SIZES))]
    y = lambda ms: top + ploth * (hi - math.log10(ms)) / (hi - lo)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">RK45 backend benchmark</title>',
        '<desc id="description">Median elapsed time per eight-step float64 RK45 solve by state size and backend, on a logarithmic time axis. Smaller is faster.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#192434">',
        '<text x="45" y="46" font-size="27" font-weight="700">ODE backend benchmark · RK45</text>',
        f'<text x="45" y="72" font-size="14" fill="#526177">8 fixed steps · float64 · median of {report["rounds"]} rounds · lower is faster</text>',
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
    for i, n in enumerate(SIZES):
        x = xs[i]
        out.append(f'<text x="{x:.1f}" y="{top+ploth+22}" text-anchor="middle" font-size="13">{n:,}</text>')
    out.append(f'<text x="{left+plotw/2}" y="{top+ploth+44}" text-anchor="middle" font-size="12" fill="#526177">Number of state components</text>')
    for mode in present:
        points = " ".join(f"{xs[i]:.1f},{y(lookup[n,mode]):.1f}" for i, n in enumerate(SIZES))
        color = COLORS[mode]
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
        for i, n in enumerate(SIZES):
            out.append(f'<circle cx="{xs[i]:.1f}" cy="{y(lookup[n,mode]):.1f}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>')
    out.append('<line x1="45" y1="490" x2="955" y2="490" stroke="#d8dee8"/>')
    out.append('<text x="45" y="510" font-size="13" font-weight="700">State count</text>')
    for j, mode in enumerate(present):
        x = 200 + j * 150
        out.append(f'<text x="{x}" y="510" text-anchor="middle" fill="{COLORS[mode]}" font-size="12" font-weight="700">{LABELS[mode]}</text>')
    for i, n in enumerate(SIZES):
        yy = 535 + i * 22
        out.append(f'<text x="45" y="{yy}" font-size="13" font-weight="600">{n:,}</text>')
        for j, mode in enumerate(present):
            x = 200 + j * 150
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
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks" / "ode")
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
