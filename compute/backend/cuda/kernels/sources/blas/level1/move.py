"""Strided copy and swap in portable PTX."""

from sources.shared.vector_template import render_entry

OPS = ("copy", "swap")


def render(op, dtype, size):
    body = ""
    if op == "swap":
        body = f"    ld.global.{dtype} %c, [%rd8];\n    st.global.{dtype} [%rd10], %c;\n"
    return render_entry(op, dtype, size, True, body)
