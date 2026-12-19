"""Shared strided PTX entry ABI and iteration; semantics supplied by the family."""

def render_entry(op, dtype, size, load_source, operation):
    body = f"""\n.visible .entry {op}_{dtype}(
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha,
    .param .{dtype} beta, .param .u64 aux, .param .u64 cols, .param .s64 rs, .param .s64 cs,
    .param .u64 inner, .param .s64 br, .param .s64 bc,
    .param .u64 offsets, .param .u64 indices
) {{
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<12>;
    .reg .{dtype} %a, %b, %c, %d;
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
    if load_source:
        body += f"""    mul.lo.s64 %rd9, %rd5, %rd4;
    mul.lo.s64 %rd9, %rd9, {size};
    add.u64 %rd10, %rd3, %rd9;
    ld.global.{dtype} %b, [%rd10];
"""
    body += operation
    body += f"""    st.global.{dtype} [%rd8], %b;
    add.u64 %rd5, %rd5, %rd6;
    bra loop;
done:
    ret;
}}
"""
    return body
