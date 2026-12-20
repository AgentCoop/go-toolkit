# Automatic differentiation

Reserved numerical algorithms for computing derivatives of programs.
The planned implementation is general-purpose, not restricted to learning.

| Package | Planned responsibility |
| --- | --- |
| `forward` | Forward-mode derivatives and Jacobian-vector products |
| `reverse` | Reverse-mode derivatives and vector-Jacobian products |
| `rule` | Local derivative rules for differentiable operations |
| `tape` | Operation recording and the derivative-specific dependency representation |

A differentiation graph includes mathematical operation and derivative
information. The existing [compute execution graph](../../../../compute/graph/README.md)
schedules asynchronous numerical work and tracks memory hazards; it is not
an automatic differentiation tape. Differentiation implementations may
construct executable computations through typed compute operations without
requiring changes to generic graph data structures.

Validate derivative rules using analytic references and finite differences.
Make ownership, gradient accumulation, mutation, shared subexpressions,
unsupported derivatives and higher-order derivative support explicit.
