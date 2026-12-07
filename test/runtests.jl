using Test
using BayesFit
using JLD2

@testset "BayesFit" begin
    include("test_parameters.jl")
    include("test_responses.jl")
    include("test_losses.jl")
    include("test_acquisitions.jl")
    include("test_optimizer.jl")
    include("test_constraints.jl")
    include("test_checkpoint.jl")
    include("test_advanced.jl")
    include("test_regressions.jl")
end
