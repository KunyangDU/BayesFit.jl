using Documenter
using BayesFit

makedocs(
    sitename = "BayesFit",
    modules = [BayesFit],
    pages = ["Home" => "index.md"],
    warnonly = true,
)

deploydocs(repo = "github.com/example/BayesFit.jl.git"; push_preview = true)
