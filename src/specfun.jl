# =============================================================================
# Re-export SpecialFunctions under internal names for consistency
# =============================================================================

using SpecialFunctions: loggamma, digamma, trigamma

const _loggamma = loggamma
const _digamma = digamma
const _trigamma = trigamma
