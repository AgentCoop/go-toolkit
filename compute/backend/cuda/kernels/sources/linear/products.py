"""Dense and canonical CSR linear products and rank updates in portable PTX."""

def render():
    kernels = []
    # Dense reference kernels: grid-stride traversal with one output per thread.
    # GEMM is intentionally untiled; the ABI permits a later optimized variant.
    for dtype,size in (("f32",4),("f64",8)):
        zero="0f00000000" if size==4 else "0d0000000000000000"
        for op in ("gemv","gemm","ger"):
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
            if op=="gemv":
                body+=f"""    mul.lo.s64 %rd14,%rd12,%rd2;
    mul.lo.s64 %rd14,%rd14,{size};
    add.u64 %rd15,%rd1,%rd14;
    mul.lo.s64 %rd16,%rd12,%rd7;
    mov.u64 %rd17,0;
    mov.{dtype} %sum,{zero};
    setp.eq.{dtype} %p,%a,{zero};
    @%p bra finish;
loop:
    setp.ge.u64 %p,%rd17,%rd6;
    @%p bra finish;
    mul.lo.s64 %rd18,%rd17,%rd8;
    add.s64 %rd18,%rd18,%rd16;
    mul.lo.s64 %rd18,%rd18,{size};
    add.u64 %rd18,%rd18,%rd5;
    mul.lo.s64 %rd19,%rd17,%rd4;
    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd3;
    ld.global.{dtype} %u,[%rd18];
    ld.global.{dtype} %v,[%rd19];
    mul.rn.{dtype} %u,%u,%v;
    add.rn.{dtype} %sum,%sum,%u;
    add.u64 %rd17,%rd17,1;
    bra loop;
"""
            else:
                body+=f"""    div.u64 %rd14,%rd12,%rd6;
    rem.u64 %rd16,%rd12,%rd6;
    mul.lo.s64 %rd15,%rd14,%rd2;
    mul.lo.s64 %rd18,%rd16,%rd8;
    add.s64 %rd15,%rd15,%rd18;
    mul.lo.s64 %rd15,%rd15,{size};
    add.u64 %rd15,%rd1,%rd15;
"""
                if op=="gemm":
                    body+=f"""    mov.u64 %rd17,0;
    mov.{dtype} %sum,{zero};
    setp.eq.{dtype} %p,%a,{zero};
    @%p bra finish;
loop:
    setp.ge.u64 %p,%rd17,%rd9;
    @%p bra finish;
    mul.lo.s64 %rd18,%rd14,%rd4;
    mul.lo.s64 %rd19,%rd17,%rd7;
    add.s64 %rd18,%rd18,%rd19;
    mul.lo.s64 %rd18,%rd18,{size};
    add.u64 %rd18,%rd18,%rd3;
    mul.lo.s64 %rd19,%rd17,%rd10;
    mul.lo.s64 %rd20,%rd16,%rd11;
    add.s64 %rd19,%rd19,%rd20;
    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd5;
    ld.global.{dtype} %u,[%rd18];
    ld.global.{dtype} %v,[%rd19];
    mul.rn.{dtype} %u,%u,%v;
    add.rn.{dtype} %sum,%sum,%u;
    add.u64 %rd17,%rd17,1;
    bra loop;
"""
                else:
                    body+=f"""    mul.lo.s64 %rd18,%rd14,%rd4;
    mul.lo.s64 %rd18,%rd18,{size};
    add.u64 %rd18,%rd18,%rd3;
    mul.lo.s64 %rd19,%rd16,%rd7;
    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd5;
    ld.global.{dtype} %u,[%rd18];
    ld.global.{dtype} %v,[%rd19];
    mul.rn.{dtype} %sum,%u,%v;
    mul.rn.{dtype} %sum,%sum,%a;
    ld.global.{dtype} %u,[%rd15];
    add.rn.{dtype} %sum,%sum,%u;
    bra store;
"""
            if op!="ger":
                body+=f"""finish:
    mul.rn.{dtype} %sum,%sum,%a;
    setp.eq.{dtype} %p,%b,{zero};
    @%p bra store;
    ld.global.{dtype} %u,[%rd15];
    mul.rn.{dtype} %u,%u,%b;
    add.rn.{dtype} %sum,%sum,%u;
"""
            body+=f"""store:
    st.global.{dtype} [%rd15],%sum;
    add.u64 %rd12,%rd12,%rd13;
    bra outer;
done:
    ret;
}}
"""
            kernels.append(body)

    # Canonical CSR int32 structure, one output per thread.
    for dtype,size in (("f32",4),("f64",8)):
        zero="0f00000000" if size==4 else "0d0000000000000000"
        for op in ("spmv","spmm"):
            body=f"""
.visible .entry {op}_{dtype}(
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha,
    .param .{dtype} beta, .param .u64 aux, .param .u64 cols, .param .s64 rs, .param .s64 cs,
    .param .u64 inner, .param .s64 br, .param .s64 bc,
    .param .u64 offsets, .param .u64 indices
) {{
    .reg .pred %p;
    .reg .b32 %r<8>;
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
    ld.param.u64 %rd9,[offsets];
    ld.param.u64 %rd10,[indices];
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
            if op=="spmv":
                body+=f"""    mov.u64 %rd14,%rd12;
    mov.u64 %rd16,0;
    mul.lo.s64 %rd15,%rd12,%rd2;
"""
            else:
                body+=f"""    div.u64 %rd14,%rd12,%rd6;
    rem.u64 %rd16,%rd12,%rd6;
    mul.lo.s64 %rd15,%rd14,%rd2;
    mul.lo.s64 %rd18,%rd16,%rd8;
    add.s64 %rd15,%rd15,%rd18;
"""
            body+=f"""    mul.lo.s64 %rd15,%rd15,{size};
    add.u64 %rd15,%rd1,%rd15;
    mov.{dtype} %sum,{zero};
    setp.eq.{dtype} %p,%a,{zero};
    @%p bra finish;
    mul.lo.u64 %rd17,%rd14,4;
    add.u64 %rd17,%rd17,%rd9;
    ld.global.u32 %r5,[%rd17];
    ld.global.u32 %r6,[%rd17+4];
loop:
    setp.ge.u32 %p,%r5,%r6;
    @%p bra finish;
    cvt.u64.u32 %rd18,%r5;
    mul.lo.u64 %rd19,%rd18,4;
    add.u64 %rd19,%rd19,%rd10;
    ld.global.u32 %r7,[%rd19];
    cvt.u64.u32 %rd19,%r7;
    mul.lo.s64 %rd19,%rd19,%rd4;
"""
            if op=="spmm":
                body+="""    mul.lo.s64 %rd20,%rd16,%rd7;
    add.s64 %rd19,%rd19,%rd20;
"""
            body+=f"""    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd3;
    mul.lo.u64 %rd18,%rd18,{size};
    add.u64 %rd18,%rd18,%rd5;
    ld.global.{dtype} %u,[%rd18];
    ld.global.{dtype} %v,[%rd19];
    mul.rn.{dtype} %u,%u,%v;
    add.rn.{dtype} %sum,%sum,%u;
    add.u32 %r5,%r5,1;
    bra loop;
finish:
    mul.rn.{dtype} %sum,%sum,%a;
    setp.eq.{dtype} %p,%b,{zero};
    @%p bra store;
    ld.global.{dtype} %u,[%rd15];
    mul.rn.{dtype} %u,%u,%b;
    add.rn.{dtype} %sum,%sum,%u;
store:
    st.global.{dtype} [%rd15],%sum;
    add.u64 %rd12,%rd12,%rd13;
    bra outer;
done:
    ret;
}}
"""
            kernels.append(body)

    return "".join(kernels)
