"""Render strided vector kernels in portable PTX syntax."""


def render():
    header = ".version 6.0\n.target sm_50\n.address_size 64\n"
    kernels = []
    for dtype, size in (("f32", 4), ("f64", 8)):
        for op in ("axpy", "scale", "copy", "scale_scalar", "fill", "axpby", "add", "sub", "mul", "div", "swap", "axpy_scalar"):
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
            if op in ("axpy", "copy", "axpby", "add", "sub", "mul", "div", "swap", "axpy_scalar"):
                body += f"""    mul.lo.s64 %rd9, %rd5, %rd4;
    mul.lo.s64 %rd9, %rd9, {size};
    add.u64 %rd10, %rd3, %rd9;
    ld.global.{dtype} %b, [%rd10];
"""
            if op in ("axpy", "axpy_scalar"):
                if op == "axpy_scalar":
                    body += f"    ld.param.u64 %rd11, [aux];\n    ld.global.{dtype} %a, [%rd11];\n"
                body += f"""    ld.global.{dtype} %c, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
    add.rn.{dtype} %b, %c, %b;
"""
            elif op == "fill":
                body += f"    mov.{dtype} %b, %a;\n"
            elif op == "axpby":
                body += f"""    ld.param.{dtype} %d, [beta];
    ld.global.{dtype} %c, [%rd8];
    mul.rn.{dtype} %b, %b, %a;
    mul.rn.{dtype} %c, %c, %d;
    add.rn.{dtype} %b, %b, %c;
"""
            elif op in ("add", "sub", "mul", "div"):
                body += f"    ld.global.{dtype} %c, [%rd8];\n    {op}.rn.{dtype} %b, %c, %b;\n"
            elif op == "swap":
                body += f"    ld.global.{dtype} %c, [%rd8];\n    st.global.{dtype} [%rd10], %c;\n"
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

    # Reference triangular solve: one sequential lane per right-hand side.
    # A separate synchronous diagonal check detects singular coefficients
    # before the output is modified.
    for dtype,size in (("f32",4),("f64",8)):
        zero="0f00000000" if size==4 else "0d0000000000000000"
        params=f"""
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha,
    .param .{dtype} beta, .param .u64 aux, .param .u64 cols, .param .s64 rs, .param .s64 cs,
    .param .u64 inner, .param .s64 br, .param .s64 bc,
    .param .u64 offsets, .param .u64 indices
"""
        kernels.append(f"""
.visible .entry tri_check_{dtype}({params}) {{
    .reg .pred %p;
    .reg .b32 %r;
    .reg .b64 %rd<10>;
    .reg .{dtype} %v;
    mov.u32 %r,%tid.x;
    setp.ne.u32 %p,%r,0;
    @%p bra done;
    ld.param.u64 %rd0,[y];
    ld.param.u64 %rd1,[x];
    ld.param.s64 %rd2,[xs];
    ld.param.s64 %rd3,[rs];
    ld.param.u64 %rd4,[cols];
    add.s64 %rd2,%rd2,%rd3;
    mul.lo.s64 %rd2,%rd2,{size};
    mov.u64 %rd5,0;
    mov.u32 %r,0;
loop:
    setp.ge.u64 %p,%rd5,%rd4;
    @%p bra store;
    mul.lo.s64 %rd6,%rd5,%rd2;
    add.u64 %rd6,%rd6,%rd1;
    ld.global.{dtype} %v,[%rd6];
    setp.eq.{dtype} %p,%v,{zero};
    @%p bra singular;
    add.u64 %rd5,%rd5,1;
    bra loop;
singular:
    mov.u32 %r,1;
store:
    st.global.u32 [%rd0],%r;
done:
    ret;
}}
""")
        kernels.append(f"""
.visible .entry tri_solve_{dtype}({params}) {{
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<32>;
    .reg .{dtype} %sum,%u,%v;
    ld.param.u64 %rd0,[n];
    ld.param.u64 %rd1,[y];
    ld.param.s64 %rd2,[ys];
    ld.param.u64 %rd3,[x];
    ld.param.s64 %rd4,[xs];
    ld.param.u64 %rd5,[cols];
    ld.param.s64 %rd6,[rs];
    ld.param.s64 %rd7,[cs];
    ld.param.u64 %rd8,[inner];
    ld.param.s64 %rd9,[br];
    ld.param.u64 %rd21,[aux];
    setp.eq.u64 %p,%rd21,0;
    @%p bra valid;
    ld.global.u32 %r4,[%rd21];
    setp.ne.u32 %p,%r4,0;
    @%p bra done;
valid:
    mov.u32 %r0,%ctaid.x;
    mov.u32 %r1,%ntid.x;
    mov.u32 %r2,%tid.x;
    mov.u32 %r3,%nctaid.x;
    mad.lo.u32 %r4,%r0,%r1,%r2;
    cvt.u64.u32 %rd10,%r4;
    mul.lo.u32 %r4,%r3,%r1;
    cvt.u64.u32 %rd11,%r4;
rhs:
    setp.ge.u64 %p,%rd10,%rd0;
    @%p bra done;
    mul.lo.s64 %rd12,%rd10,%rd7;
    mov.u64 %rd13,0;
row:
    setp.ge.u64 %p,%rd13,%rd5;
    @%p bra nextrhs;
    setp.ne.u64 %p,%rd8,0;
    @%p bra upper;
    mov.u64 %rd14,%rd13;
    mov.u64 %rd15,0;
    mov.u64 %rd16,%rd14;
    bra init;
upper:
    sub.u64 %rd14,%rd5,1;
    sub.u64 %rd14,%rd14,%rd13;
    add.u64 %rd15,%rd14,1;
    mov.u64 %rd16,%rd5;
init:
    mul.lo.s64 %rd17,%rd14,%rd2;
    add.s64 %rd17,%rd17,%rd12;
    mul.lo.s64 %rd17,%rd17,{size};
    add.u64 %rd17,%rd17,%rd1;
    ld.global.{dtype} %sum,[%rd17];
    mul.lo.s64 %rd18,%rd14,%rd4;
dot:
    setp.ge.u64 %p,%rd15,%rd16;
    @%p bra diagonal;
    mul.lo.s64 %rd19,%rd15,%rd6;
    add.s64 %rd19,%rd19,%rd18;
    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd3;
    mul.lo.s64 %rd20,%rd15,%rd2;
    add.s64 %rd20,%rd20,%rd12;
    mul.lo.s64 %rd20,%rd20,{size};
    add.u64 %rd20,%rd20,%rd1;
    ld.global.{dtype} %u,[%rd19];
    ld.global.{dtype} %v,[%rd20];
    mul.rn.{dtype} %u,%u,%v;
    sub.rn.{dtype} %sum,%sum,%u;
    add.u64 %rd15,%rd15,1;
    bra dot;
diagonal:
    setp.ne.u64 %p,%rd9,0;
    @%p bra store;
    mul.lo.s64 %rd19,%rd14,%rd6;
    add.s64 %rd19,%rd19,%rd18;
    mul.lo.s64 %rd19,%rd19,{size};
    add.u64 %rd19,%rd19,%rd3;
    ld.global.{dtype} %u,[%rd19];
    div.rn.{dtype} %sum,%sum,%u;
store:
    st.global.{dtype} [%rd17],%sum;
    add.u64 %rd13,%rd13,1;
    bra row;
nextrhs:
    add.u64 %rd10,%rd10,%rd11;
    bra rhs;
done:
    ret;
}}
""")
    return header + "".join(kernels)
