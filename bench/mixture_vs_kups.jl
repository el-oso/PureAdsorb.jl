# Compares a PureAdsorb binary GCMC result (bench/gpu/mixture_gcmc.jl) with the kUPS v1.1.0 result
# for the same case (bench/run_kups_mixture.sh main): per-species loading and total energy, each
# difference in combined standard errors. Several kUPS files (independent seeds) are pooled: the
# pooled value is the mean of the runs and its standard error is sqrt(sum of squared standard
# errors) / runs, each run's standard error coming from kUPS's own block averaging. kUPS reports
# the full system energy including the host-host term; each run's zero-guest baseline is subtracted,
# since PureAdsorb's energy never includes it. Usage:
#   julia --project=bench/gpu bench/mixture_vs_kups.jl <pureadsorb.json> <kups.json>...
# Writes bench/results/pureadsorb_mixture_vs_kups_<case>_<host>_<date>_<commit>.json and prints a table.
using JSON, Statistics

pa = JSON.parsefile(ARGS[1])
kups = JSON.parsefile.(ARGS[2:end])
all(k -> k["meta"]["case"] == pa["meta"]["case"], kups) || error("cases differ")

cse(a, b) = sqrt(a^2 + b^2)
pool(means, sems) = (mean(means), sqrt(sum(abs2, sems)) / length(means))
rows = Any[]
function add!(quantity, p_mean, p_sem, k_mean, k_sem)
    c = cse(p_sem, k_sem)
    return push!(rows, (; quantity, pureadsorb = p_mean, pureadsorb_sem = p_sem, kups = k_mean, kups_sem = k_sem, combined_sem = c, deviation_sigma = (p_mean - k_mean) / c))
end
for (s, file) in enumerate(pa["meta"]["files"])
    p = pa["loading"][s]
    k_mean, k_sem = pool([k["main"]["loading"]["mean"][s] for k in kups], [k["main"]["loading"]["sem"][s] for k in kups])
    add!("loading $(replace(file, ".yaml" => ""))", p["mean"], p["sem"], k_mean, k_sem)
end
k_energy, k_energy_sem = pool(
    [k["main"]["energy"]["mean"] - k["baseline"]["energy"]["mean"] for k in kups],
    [cse(k["main"]["energy"]["sem"], k["baseline"]["energy"]["sem"]) for k in kups],
)
add!("energy (eV)", pa["energy"]["mean"], pa["energy"]["sem"], k_energy, k_energy_sem)
println("kUPS runs pooled: ", length(kups))
for r in rows
    println(rpad(r.quantity, 20), "PureAdsorb ", round(r.pureadsorb; digits = 4), " +/- ", round(r.pureadsorb_sem; digits = 4), "   kUPS ", round(r.kups; digits = 4), " +/- ", round(r.kups_sem; digits = 4), "   ", round(r.deviation_sigma; digits = 2), " sigma")
end

meta = (;
    case = pa["meta"]["case"], pureadsorb_commit = pa["meta"]["commit"], kups_commit = kups[1]["meta"]["kups_commit"],
    pureadsorb_file = basename(ARGS[1]), kups_files = basename.(ARGS[2:end]), kups_runs = length(kups), host = pa["meta"]["host"],
)
out = joinpath(@__DIR__, "results", "pureadsorb_mixture_vs_kups_$(meta.case)_$(meta.host)_$(replace(first(pa["meta"]["date"], 10), "-" => ""))_$(meta.pureadsorb_commit).json")
open(io -> JSON.print(io, (; meta, rows), 2), out, "w")
println("wrote $out")
