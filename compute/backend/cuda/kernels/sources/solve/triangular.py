"""Portable triangular solve, one sequential lane per right-hand side."""

from sources.shared.triangular_abi import params as entry_params


def render(dtype, size):
    params = entry_params(dtype)
    return f"""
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
"""
