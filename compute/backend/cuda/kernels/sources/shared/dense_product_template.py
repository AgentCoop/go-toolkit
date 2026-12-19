"""Portable dense BLAS launch ABI and output traversal helpers."""


def matrix_output(size):
    return f"""    div.u64 %rd14,%rd12,%rd6;
    rem.u64 %rd16,%rd12,%rd6;
    mul.lo.s64 %rd15,%rd14,%rd2;
    mul.lo.s64 %rd18,%rd16,%rd8;
    add.s64 %rd15,%rd15,%rd18;
    mul.lo.s64 %rd15,%rd15,{size};
    add.u64 %rd15,%rd1,%rd15;
"""

def render_entry(op, dtype, size, operation, accumulate=True):
    zero = "0f00000000" if size == 4 else "0d0000000000000000"
    body=f"""
.visible .entry {op}_{dtype}(
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha,
    .param .{dtype} beta, .param .u64 aux, .param .u64 cols, .param .s64 rs, .param .s64 cs,
    .param .u64 inner, .param .s64 br, .param .s64 bc,
    .param .u64 offsets, .param .u64 indices
) {{
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<32>;
    .reg .{dtype} %a,%b,%sum,%u,%v;
    ld.param.u64 %rd0,[n];
    ld.param.u64 %rd1,[y];
    ld.param.s64 %rd2,[ys];
    ld.param.u64 %rd3,[x];
    ld.param.s64 %rd4,[xs];
    ld.param.u64 %rd5,[aux];
    ld.param.u64 %rd6,[cols];
    ld.param.s64 %rd7,[rs];
    ld.param.s64 %rd8,[cs];
    ld.param.u64 %rd9,[inner];
    ld.param.s64 %rd10,[br];
    ld.param.s64 %rd11,[bc];
    ld.param.{dtype} %a,[alpha];
    ld.param.{dtype} %b,[beta];
    mov.u32 %r0,%ctaid.x;
    mov.u32 %r1,%ntid.x;
    mov.u32 %r2,%tid.x;
    mov.u32 %r3,%nctaid.x;
    mad.lo.u32 %r4,%r0,%r1,%r2;
    cvt.u64.u32 %rd12,%r4;
    mul.lo.u32 %r4,%r3,%r1;
    cvt.u64.u32 %rd13,%r4;
outer:
    setp.ge.u64 %p,%rd12,%rd0;
    @%p bra done;
"""
    body += operation
    if accumulate:
        dimension = "%rd9" if op == "gemm" else "%rd6"
        body+=f"""finish:
    setp.eq.u64 %p,{dimension},0;
    @%p bra accumulate_beta;
    mul.rn.{dtype} %sum,%sum,%a;
accumulate_beta:
    setp.eq.{dtype} %p,%b,{zero};
    @%p bra store;
    ld.global.{dtype} %u,[%rd15];
    mul.rn.{dtype} %u,%u,%b;
    add.rn.{dtype} %sum,%sum,%u;
"""
    body+=f"""store:
    st.global.{dtype} [%rd15],%sum;
next:
    add.u64 %rd12,%rd12,%rd13;
    bra outer;
done:
    ret;
}}
"""
    return body
