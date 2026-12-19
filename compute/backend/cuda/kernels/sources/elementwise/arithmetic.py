"""Strided pointwise arithmetic in portable PTX."""

from sources.shared.vector_template import render_entry

OPS = ("axpy", "scale", "scale_scalar", "axpby", "add", "sub", "mul", "div", "axpy_scalar")


def render(op, dtype, size):
    body = ""
    if op in ("axpy", "axpy_scalar"):
        if op == "axpy_scalar":
            body += f"    ld.param.u64 %rd11, [aux];\n    ld.global.{dtype} %a, [%rd11];\n"
        body += f"""    ld.global.{dtype} %c, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
    add.rn.{dtype} %b, %c, %b;
"""
    elif op == "axpby":
        body += f"""    ld.param.{dtype} %d, [beta];
    ld.global.{dtype} %c, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
    mul.rn.{dtype} %c, %c, %d;
    add.rn.{dtype} %b, %b, %c;
"""
    elif op in ("add", "sub", "mul", "div"):
        body += f"    ld.global.{dtype} %c, [%rd8];\n    {op}.rn.{dtype} %b, %c, %b;\n"
    elif op in ("scale", "scale_scalar"):
        if op == "scale_scalar":
            body += f"    ld.global.{dtype} %a, [%rd3];\n"
        body += f"""    ld.global.{dtype} %b, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
"""
    return render_entry(op, dtype, size, op not in ("scale", "scale_scalar"), body)
