#!/usr/bin/env python3
"""Generate the six simple strided vector kernels in portable PTX syntax."""
from pathlib import Path

header = ".version 6.0\n.target sm_50\n.address_size 64\n"
kernels = []
for dtype, size in (("f32", 4), ("f64", 8)):
    for op in ("axpy", "scale", "copy", "scale_scalar"):
        body = f"""\n.visible .entry {op}_{dtype}(
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha
) {{
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<12>;
    .reg .{dtype} %a, %b, %c;
    ld.param.u64 %rd0, [n];
    ld.param.u64 %rd1, [y];
    ld.param.s64 %rd2, [ys];
    ld.param.u64 %rd3, [x];
    ld.param.s64 %rd4, [xs];
    ld.param.{dtype} %a, [alpha];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %nctaid.x;
    mad.lo.u32 %r4, %r0, %r1, %r2;
    cvt.u64.u32 %rd5, %r4;
    mul.lo.u32 %r4, %r3, %r1;
    cvt.u64.u32 %rd6, %r4;
loop:
    setp.ge.u64 %p, %rd5, %rd0;
    @%p bra done;
    mul.lo.s64 %rd7, %rd5, %rd2;
    mul.lo.s64 %rd7, %rd7, {size};
    add.u64 %rd8, %rd1, %rd7;
"""
        if op in ("axpy", "copy"):
            body += f"""    mul.lo.s64 %rd9, %rd5, %rd4;
    mul.lo.s64 %rd9, %rd9, {size};
    add.u64 %rd10, %rd3, %rd9;
    ld.global.{dtype} %b, [%rd10];
"""
        if op == "axpy":
            body += f"""    ld.global.{dtype} %c, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
    add.rn.{dtype} %b, %c, %b;
"""
        elif op in ("scale", "scale_scalar"):
            if op == "scale_scalar":
                body += f"    ld.global.{dtype} %a, [%rd3];\n"
            body += f"""    ld.global.{dtype} %b, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
"""
        body += f"""    st.global.{dtype} [%rd8], %b;
    add.u64 %rd5, %rd5, %rd6;
    bra loop;
done:
    ret;
}}
"""
        kernels.append(body)
Path(__file__).with_name("vector.ptx").write_text(header + "".join(kernels))
