"""Compose the legacy portable vector ABI image in stable symbol order."""

from sources.aggregate import validation
from sources.elementwise import arithmetic
from sources.generation import constant
from sources.linear import products
from sources.representation import move
from sources.solve import triangular

HEADER = ".version 6.0\n.target sm_50\n.address_size 64\n"
DTYPES = (("f32", 4), ("f64", 8))
# Preserve the image layout independently of semantic source ownership.
OPS = ("axpy", "scale", "copy", "scale_scalar", "fill", "axpby", "add", "sub", "mul", "div", "swap", "axpy_scalar")
RENDERERS = {op: family.render for family in (arithmetic, constant, move) for op in family.OPS}


def render():
    kernels = [HEADER]
    for dtype, size in DTYPES:
        for op in OPS:
            kernels.append(RENDERERS[op](op, dtype, size))
    kernels.append(products.render())
    for dtype, size in DTYPES:
        kernels.append(validation.render(dtype, size))
        kernels.append(triangular.render(dtype, size))
    return "".join(kernels)
