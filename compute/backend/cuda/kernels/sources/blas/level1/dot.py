"""BLAS Level 1 dot reduction."""

from sources.shared.reduction_template import add_combiner, render_entry


def render(dtype, warp=False):
    size = 4 if dtype == "f32" else 8
    body = f"""    mul.lo.s64 %rd10, %rd6, %rd4;
    mul.lo.s64 %rd10, %rd10, {size};
    add.u64 %rd11, %rd3, %rd10;
    ld.global.{dtype} %other, [%rd11];
    mul.rn.{dtype} %value, %input, %other;
"""
    return render_entry("dot", dtype, warp, dtype, body, add_combiner(dtype))
