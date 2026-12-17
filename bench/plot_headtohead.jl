# Draws bench/results/widom_vs_kups.png: marginal insertion rate, kUPS v1.1.0 vs PureAdsorb
# e85ca1e, Float64, on the same RTX 4070 eGPU. No benchmark runs here, only the committed
# result files named below. PA_PLOT_OUT overrides the output path, e.g. the docs copy:
#   PA_PLOT_OUT=docs/src/assets/widom_vs_kups.png julia --project=bench bench/plot_headtohead.jl
#
# kUPS's times are whole-process wall time (Python/JAX startup, compilation, and the timed
# insertions); PureAdsorb's are warm in-process samples. Comparing ninsert/t directly would put
# a per-process cost against a per-call one on the same footing, so both series use the same
# fit instead: t = intercept + ninsert/rate by ordinary least squares over the median time at
# each of three ninsert points, and the bar is the fitted rate. All points are single-cycle
# runs (one kUPS cycle holding every insertion).
using CairoMakie, JSON, Statistics

resultsdir = joinpath(@__DIR__, "results")
const DATE = "20261215"
const PA_REV = "e85ca1e"

function fit_rate(ninsert::AbstractVector, t::AbstractVector)
    xm, ym = mean(ninsert), mean(t)
    slope = sum((ninsert .- xm) .* (t .- ym)) / sum(abs2, ninsert .- xm)
    return 1 / slope
end

# kUPS verification runs: tab-separated rows (setup, nsys, cycles, insertions per cycle,
# total insertions, repetition, "seconds exit-status").
function kups_rate(setup, nsys)
    rows = [split(l, '\t') for l in eachline(joinpath(resultsdir, "verify_$DATE", "results.tsv"))]
    rows = filter(r -> length(r) >= 7 && r[1] == setup && parse(Int, r[2]) == nsys, rows)
    ninsert = sort(unique(parse(Float64, r[5]) for r in rows))
    t = [median(parse(Float64, first(split(r[7]))) for r in rows if parse(Float64, r[5]) == n) for n in ninsert]
    return fit_rate(ninsert, t)
end

# Each PureAdsorb head-to-head file holds one (nsys, ninsert) point; the three ninsert points
# of an nsys form one fit.
function pa_rate(nsys, ninserts = (10_000, 100_000, 1_000_000))
    ninsert = Float64[]
    t = Float64[]
    for n in ninserts
        path = joinpath(resultsdir, "pureadsorb_widom_headtohead_neuromancer4070_f64_nsys$(nsys)_ninsert$(n)_$(DATE)_$PA_REV.json")
        s = only(JSON.parsefile(path)["samples"])
        push!(ninsert, s["ninsert"])
        push!(t, median(Float64.(s["times_s"])))
    end
    return fit_rate(ninsert, t)
end

bars = [
    ("kUPS v1.1.0, 1 fw", kups_rate("ab_new", 1), :kups),
    ("kUPS v1.1.0, 8 fw", kups_rate("onecyc", 8), :kups),
    ("PureAdsorb $PA_REV, 1 fw", pa_rate(1), :pa),
    ("PureAdsorb $PA_REV, 8 fw", pa_rate(8), :pa),
]
for b in bars
    println(rpad(b[1], 28), round(Int, b[2]))
end

colors = Dict(:kups => Makie.wong_colors()[6], :pa => Makie.wong_colors()[1])

fig = Figure(size = (800, 340))
ax = Axis(
    fig[1, 1]; xlabel = "marginal insertions / s (OLS fit), Float64", xscale = log10,
    yticks = (eachindex(bars), first.(bars)), title = "Widom marginal insertion rate: PureAdsorb vs kUPS, RTX 4070"
)
rates = [b[2] for b in bars]
barplot!(ax, eachindex(bars), rates; direction = :x, color = [colors[b[3]] for b in bars])
for (i, r) in enumerate(rates)
    text!(ax, r, i; text = "$(round(Int, r))", align = (:left, :center), offset = (6, 0))
end
xlims!(ax, 1.0e3, maximum(rates) * 3)

outpath = get(ENV, "PA_PLOT_OUT", joinpath(resultsdir, "widom_vs_kups.png"))
mkpath(dirname(outpath))
save(outpath, fig)
println("wrote $outpath")
