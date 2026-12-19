#!/usr/bin/env python3
"""Run repository-wide or package-scoped Go validation and benchmarks."""
import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CUDA_PACKAGE = "./compute/backend/cuda"
KERNEL_DIR = "compute/backend/cuda/kernels"

GENERAL_PROFILES = ("unit", "race", "cpu", "vet")
SPECIAL_PROFILES = ("cuda", "cuda-jit", "generator")
ALL_PROFILES = GENERAL_PROFILES + SPECIAL_PROFILES
PROFILES = ALL_PROFILES + ("benchmark",)
CUDA_ENV = (
    "CUDA_REQUIRE_GPU",
    "CUDA_REQUIRE_GRAPH",
    "CUDA_REQUIRE_WARP_PTX",
    "CUDA_REQUIRE_NUMERICAL_PTX",
    "CUDA_CACHE_DISABLE",
)


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)


def expand_profiles(requested, scoped=False):
    """Expand all without repeats, preserving explicit profile order."""
    result = []
    for profile in requested:
        expanded = (GENERAL_PROFILES if scoped else ALL_PROFILES) if profile == "all" else (profile,)
        for name in expanded:
            if name not in result:
                result.append(name)
    return result


def build_steps(args):
    packages = tuple(args.package or ["./..."])
    strict_cuda = {"CGO_ENABLED": "1", "CUDA_REQUIRE_GPU": "1"}

    steps = {
        "unit": Step("unit", ("go", "test", "-count=1", *packages)),
        "race": Step("race", ("go", "test", "-race", "-count=1", *packages),
                     {"CGO_ENABLED": "1"}),
        "cpu": Step("cpu", ("go", "test", "-count=1", *packages),
                    {"CGO_ENABLED": "0"}),
        "vet": Step("vet", ("go", "vet", *packages)),
        "cuda": Step("cuda", ("go", "test", "-count=1", CUDA_PACKAGE), strict_cuda),
        "cuda-jit": Step("cuda-jit", ("go", "test", "-count=1", CUDA_PACKAGE), {
            **strict_cuda,
            "CUDA_CACHE_DISABLE": "1",
            "CUDA_REQUIRE_GRAPH": "1",
            "CUDA_REQUIRE_WARP_PTX": "1",
            "CUDA_REQUIRE_NUMERICAL_PTX": "1",
        }),
        "generator": Step("generator", (
            sys.executable, "-m", "unittest", "discover",
            "-s", KERNEL_DIR, "-p", "test_generate.py", "-v",
        )),
        "benchmark": Step("benchmark", (
            "go", "test", "-run", "^$", "-bench", args.bench, "-benchmem",
            f"-benchtime={args.benchtime}", f"-count={args.bench_count}", *packages,
        ), strict_cuda if args.benchmark_require_gpu else {}),
    }
    return [steps[name] for name in expand_profiles(args.profiles or ("unit",), bool(args.package))]


def step_env(step):
    # A previously exported strict CUDA flag must not turn a CPU/unit run into
    # a hardware-required run. Leave unrelated user environment unchanged.
    env = os.environ.copy()
    for key in CUDA_ENV:
        env.pop(key, None)
    env.update(step.env)
    return env


def run_steps(steps, *, fail_fast=False, dry_run=False):
    results = []
    for step in steps:
        command = shlex.join(step.command)
        overrides = " ".join(f"{key}={shlex.quote(value)}" for key, value in step.env.items())
        print(f"\n=== {step.name} ===", flush=True)
        print(f"{overrides} {command}".lstrip(), flush=True)
        if dry_run:
            continue

        started = time.monotonic()
        try:
            completed = subprocess.run(step.command, cwd=ROOT, env=step_env(step))
            code = completed.returncode
        except OSError as exc:
            print(f"Unable to start {step.name}: {exc}", file=sys.stderr, flush=True)
            code = 1
        elapsed = time.monotonic() - started
        results.append((step.name, code, elapsed))
        if code != 0 and fail_fast:
            break

    if dry_run:
        return 0

    print("\n=== Summary ===")
    passed = 0
    for name, code, elapsed in results:
        status = "PASS" if code == 0 else f"FAIL (exit {code})"
        passed += code == 0
        print(f"  {name:<12} {status:<20} {elapsed:7.2f}s")
    for step in steps[len(results):]:
        print(f"  {step.name:<12} NOT RUN")
    print(f"\n{passed}/{len(steps)} profiles passed")
    return 0 if passed == len(steps) else 1


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Without --package, all includes dedicated CUDA and PTX checks. "
                "With --package, all runs unit, race, cpu and vet for that scope; "
                "request dedicated profiles explicitly to include them. "
                "Benchmarks are never part of all."),
    )
    parser.add_argument("profiles", nargs="*", metavar="PROFILE",
                        help="unit (default), race, cpu, vet, cuda, cuda-jit, "
                             "generator, benchmark, all; multiple allowed")
    parser.add_argument("-p", "--package", action="append", metavar="PATTERN",
                        help="Go package pattern for general profiles and benchmarks "
                             "(repeatable; default: ./...)")
    parser.add_argument("--fail-fast", action="store_true", help="stop after the first failed profile")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    parser.add_argument("--bench", default=".", metavar="REGEXP", help="Go benchmark filter (default: all)")
    parser.add_argument("--benchtime", default="100ms", help="Go benchmark duration or iteration count (default: 100ms)")
    parser.add_argument("--bench-count", type=positive_int, default=1, help="benchmark repetitions (default: 1)")
    parser.add_argument("--benchmark-require-gpu", action="store_true",
                        help="require a physical GPU for selected CUDA benchmarks")
    args = parser.parse_args(argv)
    for profile in args.profiles:
        if profile not in (*PROFILES, "all"):
            parser.error(f"unknown profile {profile!r}; choose from {', '.join((*PROFILES, 'all'))}")
    if any(not package or package.startswith("-") for package in args.package or ()):
        parser.error("--package must be a non-empty package pattern, not a Go flag")
    if args.benchmark_require_gpu and "benchmark" not in args.profiles:
        parser.error("--benchmark-require-gpu requires the benchmark profile")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return run_steps(build_steps(args), fail_fast=args.fail_fast, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
