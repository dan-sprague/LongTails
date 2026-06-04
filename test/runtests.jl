using LongTails
using Test

# Modular suite. Each file is also runnable standalone, e.g.
#   julia --project=. test/test_deg.jl
@testset "LongTails" begin
    include("test_core.jl")
    include("test_dispersion.jl")
    include("test_deg.jl")
end
