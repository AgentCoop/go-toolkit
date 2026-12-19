"""Ordered min/max and index-pair merge reductions."""

# Ordered extrema carry a value and a 64-bit logical index through a shared
# tree. An invalid index is the identity; earliest NaN or equal value wins.
def extremum(kind,dtype,merge=False):
    name=f"{kind}_{'merge' if merge else dtype}"
    size=4 if dtype=="f32" else 8
    comparison="lt" if kind=="minimum" else "gt"
    def select(label):
        return f"""    setp.eq.u64 %p,%idx,0xffffffffffffffff;
    @%p bra {label}_skip;
    setp.eq.u64 %p,%bestidx,0xffffffffffffffff;
    @%p bra {label}_take;
    setp.nan.f64 %p,%value,%value;
    setp.nan.f64 %q,%best,%best;
    @%p bra {label}_nan;
    @%q bra {label}_skip;
    setp.{comparison}.f64 %p,%value,%best;
    @%p bra {label}_take;
    setp.eq.f64 %p,%value,%best;
    @!%p bra {label}_skip;
    bra {label}_tie;
{label}_nan:
    @!%q bra {label}_take;
{label}_tie:
    setp.lt.u64 %p,%idx,%bestidx;
    @!%p bra {label}_skip;
{label}_take:
    mov.u64 %bestidx,%idx;
    mov.f64 %best,%value;
{label}_skip:
"""
    body=f"""
.visible .entry {name}(
    .param .u64 n, .param .u64 x, .param .s64 xs,
    .param .u64 y, .param .s64 ys, .param .u64 out,
    .param .f64 scale
)
.reqntid 256,1,1
{{
    .reg .pred %p,%q;
    .reg .b32 %r<8>;
    .reg .b64 %rd<18>,%idx,%bestidx;
    .reg .f64 %best,%value;
    .reg .f32 %f;
    .shared .align 16 .b8 pairs[4096];
    ld.param.u64 %rd0,[n];
    ld.param.u64 %rd1,[x];
    ld.param.s64 %rd2,[xs];
    ld.param.u64 %rd3,[out];
    mov.u32 %r0,%ctaid.x;
    mov.u32 %r1,%tid.x;
    mov.u32 %r2,%nctaid.x;
    mad.lo.u32 %r3,%r0,256,%r1;
    cvt.u64.u32 %rd4,%r3;
    mul.lo.u32 %r3,%r2,256;
    cvt.u64.u32 %rd5,%r3;
    mov.u64 %bestidx,0xffffffffffffffff;
    mov.f64 %best,0d0000000000000000;
scan:
    setp.ge.u64 %p,%rd4,%rd0;
    @%p bra partial;
"""
    if merge:
        body+="""    mul.lo.u64 %rd6,%rd4,16;
    add.u64 %rd6,%rd1,%rd6;
    ld.global.f64 %value,[%rd6];
    ld.global.u64 %idx,[%rd6+8];
"""
    else:
        body+=f"""    mul.lo.s64 %rd6,%rd4,%rd2;
    mul.lo.s64 %rd6,%rd6,{size};
    add.u64 %rd6,%rd1,%rd6;
    mov.u64 %idx,%rd4;
"""
        body+=("    ld.global.f32 %f,[%rd6];\n    cvt.f64.f32 %value,%f;\n" if size==4 else "    ld.global.f64 %value,[%rd6];\n")
    body+=select("scan")
    body+="""    add.u64 %rd4,%rd4,%rd5;
    bra scan;
partial:
    mov.u64 %rd7,pairs;
    cvt.u64.u32 %rd8,%r1;
    mul.lo.u64 %rd8,%rd8,16;
    add.u64 %rd8,%rd7,%rd8;
    st.shared.f64 [%rd8],%best;
    st.shared.u64 [%rd8+8],%bestidx;
    bar.sync 0;
    mov.u32 %r4,128;
tree:
    setp.ge.u32 %p,%r1,%r4;
    @%p bra barrier;
    add.u32 %r5,%r1,%r4;
    cvt.u64.u32 %rd9,%r5;
    mul.lo.u64 %rd9,%rd9,16;
    add.u64 %rd9,%rd7,%rd9;
    ld.shared.f64 %value,[%rd9];
    ld.shared.u64 %idx,[%rd9+8];
"""
    body+=select("tree")
    body+="""    st.shared.f64 [%rd8],%best;
    st.shared.u64 [%rd8+8],%bestidx;
barrier:
    bar.sync 0;
    shr.u32 %r4,%r4,1;
    setp.ne.u32 %p,%r4,0;
    @%p bra tree;
    setp.ne.u32 %p,%r1,0;
    @%p bra done;
    cvt.u64.u32 %rd10,%r0;
    mul.lo.u64 %rd10,%rd10,16;
    add.u64 %rd10,%rd3,%rd10;
    st.global.f64 [%rd10],%best;
    st.global.u64 [%rd10+8],%bestidx;
done:
    ret;
}
"""
    return body
