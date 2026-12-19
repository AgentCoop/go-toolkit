"""Shared parameter declaration for portable triangular entries."""

def params(dtype):
    params=f"""
    .param .u64 n, .param .u64 y, .param .s64 ys,
    .param .u64 x, .param .s64 xs, .param .{dtype} alpha,
    .param .{dtype} beta, .param .u64 aux, .param .u64 cols, .param .s64 rs, .param .s64 cs,
    .param .u64 inner, .param .s64 br, .param .s64 bc,
    .param .u64 offsets, .param .u64 indices
"""
    return params
