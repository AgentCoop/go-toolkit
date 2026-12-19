"""BLAS Level 1 norm stages, including the infinity norm extension."""

from sources.shared.reduction_template import add_combiner, input_value, render_entry

OPS = ("abs_sum", "abs_max", "scaled_square", "scaled_square_device")


def render(op, dtype, warp=False):
    acc = "f64"
    if op == "abs_max":
        # Explicit NaN propagation, including when a different lane sees Inf.
        def combine(a, b):
            return f"""    setp.nan.f64 %take, {b}, {b};
    setp.gt.f64 %larger, {b}, {a};
    or.pred %take, %take, %larger;
    @%take mov.f64 {a}, {b};
"""
    else:
        combine = add_combiner(acc)
    body = input_value(dtype, acc)
    if op.startswith("abs_"):
        body += "    abs.f64 %value, %value;\n"
    elif op in ("scaled_square", "scaled_square_device"):
        body += """    div.rn.f64 %value, %value, %scale;
    mul.rn.f64 %value, %value, %value;
"""
    else:
        raise ValueError(f"unsupported norm stage: {op}")
    return render_entry(op, dtype, warp, acc, body, combine,
                        device_scale=op == "scaled_square_device")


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

