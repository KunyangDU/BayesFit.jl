using Test
using BayesFit
using JLD2

const ROOT = normpath(joinpath(@__DIR__, ".."))
const COUNT_FILE = joinpath(ROOT, "TEST_COUNT")
const DOC_FILES = ["README.md", "AGENTS.md", joinpath("docs", "AGENT_GUIDE.md")]

"Replace the documented assertion count in the docs and in `TEST_COUNT`."
function update_test_count(old::Int, new::Int)
    write(COUNT_FILE, string(new, '\n'))
    for name in DOC_FILES
        path = joinpath(ROOT, name)
        isfile(path) || continue
        text = read(path, String)
        for (a, b) in (("tests-$old%20passing", "tests-$new%20passing"),
                       ("$old tests", "$new tests"),
                       ("$old 个断言", "$new 个断言"))
            text = replace(text, a => b)
        end
        write(path, text)
    end
    return new
end

"Total number of passed assertions, including nested testsets."
function count_passed(ts)
    ts isa Test.DefaultTestSet || return 0
    n = ts.n_passed
    for r in ts.results
        n += count_passed(r)
    end
    return n
end

tests = @testset "BayesFit" begin
    include("test_parameters.jl")
    include("test_responses.jl")
    include("test_losses.jl")
    include("test_acquisitions.jl")
    include("test_optimizer.jl")
    include("test_constraints.jl")
    include("test_checkpoint.jl")
    include("test_advanced.jl")
    include("test_contracts.jl")
end

# The README badge, AGENTS.md and the guide quote the size of the suite. Keep them honest:
# this block is the (single) assertion that ties those numbers to the actual count, so the
# total reported by Pkg.test() is `tests.n_passed + 1`.
@testset "documented test count" begin
    declared = parse(Int, strip(read(COUNT_FILE, String)))
    total = count_passed(tests) + 1        # plus this @test itself
    if total != declared
        if get(ENV, "UPDATE_TEST_COUNT", "0") == "1"
            update_test_count(declared, total)
            @info "TEST_COUNT and the documentation are updated to $total; re-run the suite."
        else
            @info "the suite has $total assertions but the documentation says $declared; " *
                  "run with UPDATE_TEST_COUNT=1 to refresh TEST_COUNT, README, AGENTS.md " *
                  "and docs/AGENT_GUIDE.md"
        end
    end
    @test total == declared
end
