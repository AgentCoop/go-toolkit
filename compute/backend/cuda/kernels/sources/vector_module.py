"""Compose the legacy portable vector ABI image in stable symbol order."""

from sources.blas.level1 import move, updates
from sources.blas.level2 import products as level2, triangular, validation
from sources.blas.level3 import gemm
from sources.elementwise import arithmetic
from sources.memory import fill
from sources.sparse import products as sparse

HEADER = ".version 6.0\n.target sm_50\n.address_size 64\n"
DTYPES = (("f32", 4), ("f64", 8))
# Preserve the image layout independently of domain source ownership.
OPS = ("axpy", "scale", "copy", "scale_scalar", "fill", "axpby", "add", "sub", "mul", "div", "swap", "axpy_scalar")
RENDERERS = {op: family for family in (updates, arithmetic, fill, move) for op in family.OPS}


def source_entries():
    """Yield the actual source module and its emitted entries in image order."""
    for dtype, size in DTYPES:
        for op in OPS:
            family = RENDERERS[op]
            yield family, family.render(op, dtype, size)
    for dtype, size in DTYPES:
        yield level2, level2.render("gemv", dtype, size)
        yield gemm, gemm.render(dtype, size)
        yield level2, level2.render("ger", dtype, size)
    yield sparse, sparse.render()
    for dtype, size in DTYPES:
        yield validation, validation.render(dtype, size)
        yield triangular, triangular.render(dtype, size)


def render():
    return HEADER + "".join(body for _, body in source_entries())
