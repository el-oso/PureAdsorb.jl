# Henry-regime check of the binary GCMC: at low total pressure each species' mixture loading
# equals its own Widom Henry coefficient times its fugacity, <N_s> = K_H,s * f_s. K_H,s comes from a
# `widom` runs (mean of five seeds) on the same RUBTAK 3x3x3 framework; the mixture chains run on the
# same backend. Cases and settings as in `mixture_gcmc.jl`; `PA_PRESSURE` is the total pressure in
# Pa (default 1000), `PA_NINSERT` the Widom insertions per species and seed (default 2_000_000).
using PureAdsorb, JSON, LinearAlgebra, Dates, KernelAbstractions
BLAS.set_num_threads(1)

const CASES = Dict(
    "co2_n2" => (files = ["co2.yaml", "n2.yaml"], y = [0.15, 0.85]),
    "co2_ch4" => (files = ["co2.yaml", "ch4.yaml"], y = [0.5, 0.5]),
)
case = get(ENV, "PA_CASE", "co2_n2")
backend_name = get(ENV, "PA_BACKEND", "cuda")
nsys = parse(Int, get(ENV, "PA_NSYS", "16"))
n_warm = parse(Int, get(ENV, "PA_NWARM", "1000"))
n_prod = parse(Int, get(ENV, "PA_NPROD", "20000"))
seed = parse(Int, get(ENV, "PA_SEED", "42"))
P_pa = parse(Float64, get(ENV, "PA_PRESSURE", "1000"))
ninsert = parse(Int, get(ENV, "PA_NINSERT", "2000000"))
T_k = 298.15
spec = CASES[case]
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
gl = [read_guest(joinpath(dir, f), ff) for f in spec.files]
sc = replicate(fw, (3, 3, 3))
ewald = EwaldParams(cutoff = 12.0, precision = 1.0e-6)
fug = peng_robinson_fugacity(P_pa, T_k, [g.tc for g in gl], [g.pc for g in gl], [g.omega for g in gl], spec.y, zeros(2, 2))

# Henry coefficient: mean over `nseeds` independent `widom` runs (seeds seed, seed+1, ...), with the
# standard error from the spread between seeds. A single run's block error underestimates the
# seed-to-seed spread of the estimator.
function henry(b, g; nseeds = 5, kw...)
    Ks = [widom(b, g; kw..., seed = seed + i, nblocks = 10)[1].K_H for i in 0:(nseeds - 1)]
    return (; K_H = sum(Ks) / nseeds, K_H_err = sqrt(sum(abs2, Ks .- sum(Ks) / nseeds) / (nseeds - 1) / nseeds), K_H_seeds = Ks)
end

widoms = map(g -> henry(FrameworkBatch([sc], ff, g, ewald), g; T = T_k, ninsert, backend), gl)

gs = Guests(gl...)
b = FrameworkBatch(fill(sc, nsys), ff, gs, ewald)
st = SystemState(b, gs, zeros(Int, 2, nsys), ff; T = T_k, seed, capacities = fill(100, nsys))
res = run_gcmc!(
    b, st, gs, ff; T = T_k, n_warmup = n_warm, n_production = n_prod, n_audit = 500, step_trans = fill(0.3, nsys),
    step_rot = fill(0.3, nsys), fugacity = repeat(fug.f, 1, nsys), exchange_prob = 0.5, cycle_length = 20, seed,
    nblocks = 10, backend
)

rows = map(1:2) do s
    load = sum(r.loading[s] for r in res) / nsys
    load_err = sqrt(sum(r.loading_err[s]^2 for r in res)) / nsys
    predicted = widoms[s].K_H * PureAdsorb.PASCAL * fug.f[s]
    predicted_err = widoms[s].K_H_err * PureAdsorb.PASCAL * fug.f[s]
    cse = sqrt(load_err^2 + predicted_err^2)
    (;
        species = spec.files[s], fugacity_pa = fug.f[s], K_H_A3_per_eV = widoms[s].K_H, K_H_err = widoms[s].K_H_err,
        K_H_seeds = widoms[s].K_H_seeds,
        loading = load, loading_err = load_err, predicted = predicted, predicted_err, diff_over_cse = (load - predicted) / cse,
    )
end
foreach(println, rows)

commit = try
    readchomp(`git -C $(pkgdir(PureAdsorb)) rev-parse --short HEAD`)
catch
    "unknown"
end
host = get(ENV, "PA_HOST", gethostname())
meta = (;
    case, files = spec.files, mole_fractions = spec.y, k_ij = 0.0, pressure_pa = P_pa, temperature_k = T_k, nsys,
    n_warmup = n_warm, n_production = n_prod, ninsert, seed, backend = backend_name, gpu, host, julia = string(VERSION),
    commit, date = string(now()),
)
outpath = joinpath(@__DIR__, "..", "results", "pureadsorb_mixture_henry_$(case)_$(round(Int, P_pa))Pa_$(host)_$(backend_name)_f64_$(Dates.format(now(), "yyyymmdd"))_$commit.json")
open(io -> JSON.print(io, (; meta, rows), 2), outpath, "w")
println("wrote $outpath")
