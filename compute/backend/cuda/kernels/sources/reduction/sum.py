"""General sum reduction."""

from sources.shared.reduction_template import add_combiner, input_value, render_entry


def render(dtype, warp=False):
    return render_entry("sum", dtype, warp, dtype, input_value(dtype, dtype),
                        add_combiner(dtype))
