"""Portable GEMV and GER."""

from sources.shared.dense_product_template import matrix_output, render_entry


def render(op, dtype, size):
    zero = "0f00000000" if size == 4 else "0d0000000000000000"
    body = ""
    if op == "gemv":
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
    elif op == "ger":
        body = matrix_output(size)
        body+=f"""    setp.eq.{dtype} %p,%a,{zero};
    @%p bra next;
    mul.lo.s64 %rd18,%rd14,%rd4;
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
    else:
        raise ValueError(f"unsupported Level 2 product: {op}")
    return render_entry(op, dtype, size, body, accumulate=op != "ger")
