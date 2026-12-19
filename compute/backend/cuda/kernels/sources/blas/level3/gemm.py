"""Portable untiled GEMM reference implementation."""

from sources.shared.dense_product_template import matrix_output, render_entry


def render(dtype, size):
    zero = "0f00000000" if size == 4 else "0d0000000000000000"
    body = matrix_output(size)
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
    return render_entry("gemm", dtype, size, body)
