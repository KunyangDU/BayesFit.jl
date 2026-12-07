using Documenter
using BayesFit

makedocs(
    sitename = "BayesFit",
    modules = [BayesFit],
    pages = ["Home" => "index.md"],
    warnonly = true,
)

# 发布文档时再取消注释并填上真实仓库地址
# deploydocs(repo = "github.com/ducron/BayesFit.jl.git"; push_preview = true)
