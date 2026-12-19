"""Portable diagonal validation before a triangular solve."""

from sources.shared.triangular_abi import params as entry_params


def render(dtype, size):
    zero = "0f00000000" if size == 4 else "0d0000000000000000"
    params = entry_params(dtype)
    return f"""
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
"""
