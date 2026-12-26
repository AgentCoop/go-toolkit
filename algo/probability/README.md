# Probability arithmetic

`LogSumExp` and `LogAddExp` combine log-domain weights without ordinary
probability underflow; -Inf represents zero mass. `Sigmoid` and `Softplus`
use stable branches. `Digamma` approximates the logarithmic Gamma derivative
for positive real arguments using recurrence and a Bernoulli asymptotic
expansion (NaN for invalid arguments). These primitives are used by HMMs,
CRFs, Gaussian-process classification and variational inference.
