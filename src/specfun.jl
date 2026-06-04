# =============================================================================
# Re-export SpecialFunctions under internal names for consistency
# =============================================================================

using SpecialFunctions: loggamma, digamma, trigamma, erfc, gamma_inc

const _loggamma = loggamma
const _digamma = digamma
const _trigamma = trigamma

# Two-sided normal tail p-value: P(|Z| > |z|) for Z ~ N(0,1).
_normal_2sided_p(z::Float64) = erfc(abs(z) / sqrt(2.0))

# Upper-tail chi-squared p-value: P(X > x) for X ~ χ²(df) = Q(df/2, x/2).
function _chisq_ccdf(x::Float64, df::Real)
    (x <= 0.0 || df <= 0) && return 1.0
    return gamma_inc(df / 2, x / 2, 0)[2]   # (P, Q); Q is the upper tail
end
