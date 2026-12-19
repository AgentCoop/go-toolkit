"""Independent binary arithmetic in portable PTX."""

from sources.shared.vector_template import render_entry

OPS = ("add", "sub", "mul", "div")


def render(op, dtype, size):
    body = f"    ld.global.{dtype} %c, [%rd8];\n    {op}.rn.{dtype} %b, %c, %b;\n"
    return render_entry(op, dtype, size, True, body)
