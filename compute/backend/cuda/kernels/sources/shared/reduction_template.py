"""Shared grid-stride traversal and portable/warp block-reduction template."""

THREADS = 256


def add_combiner(acc):
    def combine(a, b):
        return f"    add.rn.{acc} {a}, {a}, {b};\n"
    return combine


def input_value(dtype, acc):
    return ("    cvt.f64.f32 %value, %input;\n" if acc != dtype
            else f"    mov.{acc} %value, %input;\n")


def render_entry(op, dtype, warp, acc, transform, combine, device_scale=False):
    size = 4 if dtype == "f32" else 8
    width = 4 if acc == "f32" else 8
    zero = "0f00000000" if width == 4 else "0d0000000000000000"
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
    body += transform
    body += combine("%sum","%value")
    if device_scale:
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
