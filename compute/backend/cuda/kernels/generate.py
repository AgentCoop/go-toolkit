#!/usr/bin/env python3
"""Regenerate the embedded CUDA PTX modules."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from sources import reduction_module, vector_module

KERNEL_DIR = Path(__file__).resolve().parent
SOURCE_DIR = KERNEL_DIR / "sources"
MODULE_DIR = KERNEL_DIR / "modules"
MODULES = ("vector", "reduction", "numerical")

# These declarations must agree with the runtime's PTX compatibility checks.
TARGETS = {
    "vector.ptx": ("6.0", "sm_50"),
    "reduction.ptx": ("6.0", "sm_50"),
    "reduction_warp.ptx": ("7.0", "sm_60"),
    "numerical.ptx": ("8.8", "sm_50"),
}


def compile_numerical(nvcc, source_dir, output):
    """Compile the CUDA C++ numerical kernels using the CUDA 12.9 toolchain."""
    subprocess.run(
        [
            nvcc,
            "-ptx",
            "-std=c++14",
            "-arch=compute_50",
            "--fmad=false",
            "-Wno-deprecated-gpu-targets",
            "-U_GNU_SOURCE",
            "-D_DEFAULT_SOURCE",
            "numerical.cu",
            "-o",
            str(output),
        ],
        cwd=source_dir,
        check=True,
    )
    # NVCC occasionally emits trailing blanks in inline PTX. Normalize
    # generated text consistently rather than editing checked-in images.
    output.write_text("\n".join(line.rstrip() for line in
                               output.read_text(encoding="utf-8").splitlines())+"\n",
                      encoding="utf-8")


def validate(path):
    """Reject images that would silently change the advertised compatibility."""
    version, target = TARGETS[path.name]
    lines = set(path.read_text(encoding="utf-8").splitlines())
    for directive in (f".version {version}", f".target {target}", ".address_size 64"):
        if directive not in lines:
            raise ValueError(f"{path.name}: expected {directive}; "
                             "check the toolchain and runtime compatibility settings")


def generate(modules, nvcc, module_dir=MODULE_DIR):
    """Stage and validate all requested images before replacing any existing PTX."""
    module_dir = Path(module_dir).resolve()
    with tempfile.TemporaryDirectory(prefix=".ptx-", dir=module_dir) as temp:
        staging = Path(temp)
        outputs = []
        if "vector" in modules:
            path = staging / "vector.ptx"
            path.write_bytes(vector_module.render().encode("utf-8"))
            outputs.append(path)
        if "reduction" in modules:
            for name, warp in (("reduction.ptx", False), ("reduction_warp.ptx", True)):
                path = staging / name
                path.write_bytes(reduction_module.render(warp).encode("utf-8"))
                outputs.append(path)
        if "numerical" in modules:
            path = staging / "numerical.ptx"
            compile_numerical(nvcc, SOURCE_DIR, path)
            outputs.append(path)

        for path in outputs:
            validate(path)

        for path in outputs:
            destination = module_dir / path.name
            if destination.exists() and destination.read_bytes() == path.read_bytes():
                print(f"{path.name}: unchanged")
            else:
                path.replace(destination)
                print(f"{path.name}: generated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", action="append", choices=MODULES,
                        help="module to regenerate (repeatable; default: all)")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC") or "nvcc",
                        help="CUDA compiler path (default: NVCC or nvcc on PATH)")
    args = parser.parse_args()
    try:
        generate(args.module or MODULES, args.nvcc)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"PTX generation failed: {exc}\n")


if __name__ == "__main__":
    main()
