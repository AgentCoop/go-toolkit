"""Compose portable and warp-reduction compatibility images."""

from sources.blas.level1 import dot, norms
from sources.reduction import extrema, sum as sum_reduction

PORTABLE_HEADER = ".version 6.0\n.target sm_50\n.address_size 64\n"
WARP_HEADER = ".version 7.0\n.target sm_60\n.address_size 64\n"


def source_entries(warp=False):
    """Yield the actual source module and its emitted entries in image order."""
    for dtype in ("f32", "f64"):
        yield dot, dot.render(dtype, warp)
        yield sum_reduction, sum_reduction.render(dtype, warp)
        for op in norms.OPS:
            yield norms, norms.render(op, dtype, warp)
    yield norms, norms.FINALIZE
    for kind in ("minimum", "maximum"):
        for dtype in ("f32", "f64"):
            yield extrema, extrema.extremum(kind, dtype)
    for kind in ("minimum", "maximum"):
        yield extrema, extrema.extremum(kind, "f64", True)


def render(warp=False):
    header = WARP_HEADER if warp else PORTABLE_HEADER
    return header + "".join(body for _, body in source_entries(warp))
