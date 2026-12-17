# Single-species control for `mixture_henry.jl`: CO2 alone in RUBTAK 3x3x3 at 298.15 K, where at low
# pressure the GCMC loading equals the Widom Henry coefficient times the fugacity, <N> = K_H * f.
# K_H is the mean of five Widom seeds. Same framework, force field, cutoffs, move mix and run
# lengths as `mixture_henry.jl`, one pure
# component instead of two. `PA_PRESSURES` is a comma-separated list of pressures in Pa (default
# "50,500"), `PA_NINSERT` the Widom insertions per seed (default 2_000_000), `PA_BACKEND` "cuda" (default)
# or "cpu". Writes bench/results/pureadsorb_henry_co2_control_*.json.
using PureAdsorb, JSON, LinearAlgebra, Dates, KernelAbstractions
BLAS.set_num_threads(1)

backend_name = get(ENV, "PA_BACKEND", "cuda")
nsys = parse(Int, get(ENV, "PA_NSYS", "16"))
n_warm = parse(Int, get(ENV, "PA_NWARM", "1000"))
n_prod = parse(Int, get(ENV, "PA_NPROD", "60000"))
seed = parse(Int, get(ENV, "PA_SEED", "42"))
ninsert = parse(Int, get(ENV, "PA_NINSERT", "2000000"))
pressures = parse.(Float64, split(get(ENV, "PA_PRESSURES", "50,500"), ","))
T_k = 298.15
if backend_name == "cuda"
    using CUDA
    backend = CUDABackend()
    gpu = CUDA.name(CUDA.device())
else
    backend = KernelAbstractions.CPU()
    gpu = ""
end

dir = joinpath(pkgdir(PureAdsorb), "data")
fw = read_cif(joinpath(dir, "RUBTAK.cif"))
ff = read_forcefield(joinpath(dir, "trappe.yaml"))
g = read_guest(joinpath(dir, "co2.yaml"), ff)
sc = replicate(fw, (3, 3, 3))
ewald = EwaldParams(cutoff = 12.0, precision = 1.0e-6)
# Henry coefficient: mean over `nseeds` independent `widom` runs (seeds seed, seed+1, ...), with the
# standard error from the spread between seeds. A single run's block error underestimates the
# seed-to-seed spread of the estimator.
function henry(b, g; nseeds = 5, kw...)
    Ks = [widom(b, g; kw..., seed = seed + i, nblocks = 10)[1].K_H for i in 0:(nseeds - 1)]
    return (; K_H = sum(Ks) / nseeds, K_H_err = sqrt(sum(abs2, Ks .- sum(Ks) / nseeds) / (nseeds - 1) / nseeds), K_H_seeds = Ks)
end

K = henry(FrameworkBatch([sc], ff, g, ewald), g; T = T_k, ninsert, backend)

b = FrameworkBatch(fill(sc, nsys), ff, g, ewald; fullk = true)
rows = map(pressures) do P
    fug = peng_robinson_fugacity(P, T_k, g)
    st = SystemState(b, g, zeros(Int, nsys), ff; T = T_k, seed, capacities = fill(100, nsys))
    res = run_gcmc!(
        b, st, g, ff; T = T_k, n_warmup = n_warm, n_production = n_prod, n_audit = 500, step_trans = fill(0.3, nsys),
        step_rot = fill(0.3, nsys), fugacity = fill(fug.f, nsys), exchange_prob = 0.5, cycle_length = 20, seed,
        nblocks = 10, backend
    )
    load = sum(r.loading for r in res) / nsys
    load_err = sqrt(sum(r.loading_err^2 for r in res)) / nsys
    predicted = K.K_H * PureAdsorb.PASCAL * fug.f
    predicted_err = K.K_H_err * PureAdsorb.PASCAL * fug.f
    row = (;
        pressure_pa = P, fugacity_pa = fug.f, loading = load, loading_err = load_err, predicted, predicted_err,
        diff_over_cse = (load - predicted) / sqrt(load_err^2 + predicted_err^2),
    )
    println(row); flush(stdout)
    row
end

commit = try
    readchomp(`git -C $(pkgdir(PureAdsorb)) rev-parse --short HEAD`)
catch
    "unknown"
end
host = get(ENV, "PA_HOST", gethostname())
meta = (;
    species = "co2", k_ij = 0.0, temperature_k = T_k, nsys, n_warmup = n_warm, n_production = n_prod, ninsert, seed,
    exchange_prob = 0.5, cycle_length = 20, K_H_A3_per_eV = K.K_H, K_H_err = K.K_H_err, K_H_seeds = K.K_H_seeds, backend = backend_name,
    gpu, host, julia = string(VERSION), commit, date = string(now()),
)
outpath = joinpath(@__DIR__, "..", "results", "pureadsorb_henry_co2_control_$(host)_$(backend_name)_f64_$(Dates.format(now(), "yyyymmdd"))_$commit.json")
open(io -> JSON.print(io, (; meta, rows), 2), outpath, "w")
println("wrote $outpath")
