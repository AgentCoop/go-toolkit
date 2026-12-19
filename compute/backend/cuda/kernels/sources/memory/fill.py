"""Constant fill in portable PTX."""

from sources.shared.vector_template import render_entry

OPS = ("fill",)


def render(op, dtype, size):
    return render_entry(op, dtype, size, False, f"    mov.{dtype} %b, %a;\n")
