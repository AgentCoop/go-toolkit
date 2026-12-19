"""Generate portable shared-memory and newer warp-shuffle reduction modules."""

PORTABLE_HEADER = ".version 6.0\n.target sm_50\n.address_size 64\n"
WARP_HEADER = ".version 7.0\n.target sm_60\n.address_size 64\n"
THREADS = 256

# Each entry loads strided inputs, transforms them, accumulates a grid-stride
# per-thread partial, and reduces shared memory with a fixed binary tree.
def entry(op, dtype, warp=False):
    size = 4 if dtype == "f32" else 8
    acc = dtype if op in ("dot", "sum") else "f64"
    width = 4 if acc == "f32" else 8
    zero = "0f00000000" if width == 4 else "0d0000000000000000"
    if op == "abs_max":
        # Explicit NaN propagation, including when a different lane sees Inf.
        def combine(a, b):
            return f"""    setp.nan.f64 %take, {b}, {b};
    setp.gt.f64 %larger, {b}, {a};
    or.pred %take, %take, %larger;
    @%take mov.f64 {a}, {b};
"""
    else:
        def combine(a, b):
            return f"    add.rn.{acc} {a}, {a}, {b};\n"
    body = f"""
.visible .entry {op}_{dtype}(
    .param .u64 n, .param .u64 x, .param .s64 xs,
    .param .u64 y, .param .s64 ys, .param .u64 out,
    .param .f64 scale
)
.reqntid {THREADS}, 1, 1
{{
    .reg .pred %p, %take, %larger;
    .reg .b32 %r<8>;
    .reg .b64 %rd<15>;
    .reg .{dtype} %input, %other;
    .reg .{acc} %value, %sum;
    .reg .f64 %scale;
    .shared .align 8 .b8 shared[{(THREADS//32 if warp else THREADS)*width}];
    ld.param.u64 %rd0, [n];
    ld.param.u64 %rd1, [x];
    ld.param.s64 %rd2, [xs];
    ld.param.u64 %rd3, [y];
    ld.param.s64 %rd4, [ys];
    ld.param.u64 %rd5, [out];
    ld.param.f64 %scale, [scale];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %nctaid.x;
    mad.lo.u32 %r3, %r0, {THREADS}, %r1;
    cvt.u64.u32 %rd6, %r3;
    mul.lo.u32 %r3, %r2, {THREADS};
    cvt.u64.u32 %rd7, %r3;
    mov.{acc} %sum, {zero};
loop:
    setp.ge.u64 %p, %rd6, %rd0;
    @%p bra partial;
    mul.lo.s64 %rd8, %rd6, %rd2;
    mul.lo.s64 %rd8, %rd8, {size};
    add.u64 %rd9, %rd1, %rd8;
    ld.global.{dtype} %input, [%rd9];
"""
    if op == "dot":
        body += f"""    mul.lo.s64 %rd10, %rd6, %rd4;
    mul.lo.s64 %rd10, %rd10, {size};
    add.u64 %rd11, %rd3, %rd10;
    ld.global.{dtype} %other, [%rd11];
    mul.rn.{dtype} %value, %input, %other;
"""
    else:
        body += ("    cvt.f64.f32 %value, %input;\n" if acc != dtype
                 else f"    mov.{acc} %value, %input;\n")
        if op.startswith("abs_"):
            body += "    abs.f64 %value, %value;\n"
        elif op in ("scaled_square", "scaled_square_device"):
            body += """    div.rn.f64 %value, %value, %scale;
    mul.rn.f64 %value, %value, %value;
"""
    body += combine("%sum","%value")
    if op == "scaled_square_device":
        body = body.replace("    mov.u32 %r0, %ctaid.x;", "    ld.global.f64 %scale, [%rd3];\n    mov.u32 %r0, %ctaid.x;")
        body = body.replace("loop:\n", """    setp.eq.f64 %p, %scale, 0d0000000000000000;
    @%p bra partial;
    setp.nan.f64 %p, %scale, %scale;
    @%p bra partial;
    setp.eq.f64 %p, %scale, 0d7ff0000000000000;
    @%p bra partial;
loop:
""")
    body += """    add.u64 %rd6, %rd6, %rd7;
    bra loop;
partial:
"""
    if warp:
        # All 32 lanes reach the shuffle, including lanes with no elements.
        # FP64 is transported as two 32-bit words. No scalar is narrowed.
        def warp_tree():
            result = ""
            for delta in (16,8,4,2,1):
                if width == 4:
                    result += f"""    mov.b32 %r6, %sum;
    shfl.sync.bfly.b32 %r7, %r6, {delta}, 31, 0xffffffff;
    mov.b32 %value, %r7;
"""
                else:
                    result += f"""    mov.b64 {{%r6,%r7}}, %sum;
    shfl.sync.bfly.b32 %r6, %r6, {delta}, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r7, %r7, {delta}, 31, 0xffffffff;
    mov.b64 %value, {{%r6,%r7}};
"""
                result += combine("%sum","%value")
            return result
        body += warp_tree()
        body += f"""    mov.u64 %rd12, shared;
    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    mul.wide.u32 %rd13, %r5, {width};
    add.u64 %rd13, %rd12, %rd13;
    setp.eq.u32 %p, %r4, 0;
    @%p st.shared.{acc} [%rd13], %sum;
    bar.sync 0;
    // The entire first warp merges the eight warp partials and 24 identities.
    setp.ge.u32 %p, %r1, 32;
    @%p bra done;
    mov.{acc} %sum, {zero};
    mul.wide.u32 %rd13, %r1, {width};
    add.u64 %rd13, %rd12, %rd13;
    setp.lt.u32 %p, %r1, {THREADS//32};
    @%p ld.shared.{acc} %sum, [%rd13];
"""
        body += warp_tree()
    else:
        body += f"""    mov.u64 %rd12, shared;
    mul.wide.u32 %rd13, %r1, {width};
    add.u64 %rd13, %rd12, %rd13;
    st.shared.{acc} [%rd13], %sum;
    bar.sync 0;
    mov.u32 %r4, {THREADS//2};
tree:
    setp.ge.u32 %p, %r1, %r4;
    @%p bra sync;
    add.u32 %r5, %r1, %r4;
    mul.wide.u32 %rd14, %r5, {width};
    add.u64 %rd14, %rd12, %rd14;
    ld.shared.{acc} %value, [%rd14];
"""
        body += combine("%sum","%value")
        body += f"""    st.shared.{acc} [%rd13], %sum;
sync:
    bar.sync 0;
    shr.u32 %r4, %r4, 1;
    setp.ne.u32 %p, %r4, 0;
    @%p bra tree;
"""
    body += f"""    setp.ne.u32 %p, %r1, 0;
    @%p bra done;
    mul.wide.u32 %rd8, %r0, {width};
    add.u64 %rd8, %rd5, %rd8;
    st.global.{acc} [%rd8], %sum;
done:
    ret;
}}
"""
    return body

FINALIZE = """
.visible .entry norm2_finalize(
    .param .u64 n, .param .u64 x, .param .s64 xs,
    .param .u64 y, .param .s64 ys, .param .u64 out,
    .param .f64 scale
)
.reqntid 256, 1, 1
{
    .reg .pred %p;
    .reg .b32 %lane;
    .reg .b64 %x,%y,%out;
    .reg .f64 %s,%v;
    mov.u32 %lane,%tid.x;
    setp.ne.u32 %p,%lane,0;
    @%p bra done;
    ld.param.u64 %x,[x];
    ld.param.u64 %y,[y];
    ld.param.u64 %out,[out];
    ld.global.f64 %s,[%x];
    setp.eq.f64 %p,%s,0d0000000000000000;
    @%p bra write;
    setp.nan.f64 %p,%s,%s;
    @%p bra write;
    setp.eq.f64 %p,%s,0d7ff0000000000000;
    @%p bra write;
    ld.global.f64 %v,[%y];
    sqrt.rn.f64 %v,%v;
    mul.rn.f64 %s,%s,%v;
write:
    st.global.f64 [%out],%s;
done:
    ret;
}
"""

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
def render(warp=False):
    """Render the portable or warp-shuffle reduction image."""
    header = WARP_HEADER if warp else PORTABLE_HEADER
    return (
        header
        + "".join(entry(op, dtype, warp) for dtype in ("f32", "f64")
                  for op in ("dot", "sum", "abs_sum", "abs_max",
                             "scaled_square", "scaled_square_device"))
        + FINALIZE
        + "".join(extremum(kind, dtype) for kind in ("minimum", "maximum")
                  for dtype in ("f32", "f64"))
        + "".join(extremum(kind, "f64", True) for kind in ("minimum", "maximum"))
    )
