# Binary GCMC in RUBTAK 3x3x3, 298.15 K, 1 bar total pressure, k_ij = 0, with every other input
# taken from kUPS's own files (data/{co2,n2,ch4,trappe}.yaml and RUBTAK.cif are copies of its
# examples/ files). The two cases are the ones in bench/kups_mixture_*.yaml:
#
#   PA_CASE=co2_n2    CO2/N2  15/85
#   PA_CASE=co2_ch4   CO2/CH4 50/50
#
# `PA_BACKEND` is "cpu" (default) or "cuda"; `PA_PRECISION` "f64" (default) or "f32"; `PA_NSYS`
# independent chains in one batch (default 1); `PA_NWARM`/`PA_NPROD` cycle counts (defaults 1000 and
# 10000); `PA_SEED` (default 42); `PA_CAPACITY` molecule slots per chain (default 800);
# `PA_TAG` is appended to the output file name. Every chain is an independent replica of the same
# state point; the reported loading and energy are the mean over chains with the standard error of
# that mean, from each chain's own block-averaged error. Writes bench/results/pureadsorb_mixture_*.json.
using PureAdsorb, JSON, LinearAlgebra, Dates, Statistics, KernelAbstractions
BLAS.set_num_threads(1)

const CASES = Dict(
    "co2_n2" => (files = ["co2.yaml", "n2.yaml"], y = [0.15, 0.85]),
    "co2_ch4" => (files = ["co2.yaml", "ch4.yaml"], y = [0.5, 0.5]),
)

case = get(ENV, "PA_CASE", "co2_n2")
backend_name = get(ENV, "PA_BACKEND", "cpu")
F = get(ENV, "PA_PRECISION", "f64") == "f32" ? Float32 : Float64
nsys = parse(Int, get(ENV, "PA_NSYS", "1"))
n_warm = parse(Int, get(ENV, "PA_NWARM", "1000"))
n_prod = parse(Int, get(ENV, "PA_NPROD", "10000"))
seed = parse(Int, get(ENV, "PA_SEED", "42"))
capacity = parse(Int, get(ENV, "PA_CAPACITY", "800"))
tag = get(ENV, "PA_TAG", "")
P_pa = 1.0e5
T_k = 298.15
haskey(CASES, case) || error("PA_CASE=$case; expected one of $(collect(keys(CASES)))")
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
fw = read_cif(joinpath(dir, "RUBTAK.cif"); T = F)
ff = read_forcefield(joinpath(dir, "trappe.yaml"); T = F)
gl = [read_guest(joinpath(dir, f), ff; T = F) for f in spec.files]
gs = Guests(gl...)
sc = replicate(fw, (3, 3, 3))
ewald = EwaldParams(cutoff = F(12), precision = F(1.0e-6))
b = FrameworkBatch(fill(sc, nsys), ff, gs, ewald)
st = SystemState(b, gs, zeros(Int, 2, nsys), ff; T = F(T_k), seed, capacities = fill(capacity, nsys))
fug = peng_robinson_fugacity(
    F(P_pa), F(T_k), [g.tc for g in gl], [g.pc for g in gl], [g.omega for g in gl], F.(spec.y), zeros(F, 2, 2)
)
kw = (;
    T = F(T_k), n_audit = 500, step_trans = fill(F(0.3), nsys), step_rot = fill(F(0.3), nsys),
    fugacity = repeat(fug.f, 1, nsys), exchange_prob = 0.5, min_cycle_length = 20, seed, nblocks = 10, backend,
)
# Compile every kernel before timing.
run_gcmc!(
    b, SystemState(b, gs, zeros(Int, 2, nsys), ff; T = F(T_k), seed, capacities = fill(capacity, nsys)), gs, ff;
    kw..., n_warmup = 2, n_production = 20
)
t_run = @elapsed res = run_gcmc!(b, st, gs, ff; kw..., n_warmup = n_warm, n_production = n_prod)

combine(vals, errs) = (mean = mean(vals), sem = sqrt(sum(abs2, errs)) / length(vals))
loading = [
    (; species = s, combine([r.loading[s] for r in res], [r.loading_err[s] for r in res])...) for s in 1:2
]
energy = combine([r.energy for r in res], [r.energy_err for r in res])
max_occ = maximum(r.max_occupancy for r in res)
for s in 1:2
    println("species $s ($(spec.files[s])): loading=$(loading[s].mean) +/- $(loading[s].sem)")
end
println("energy=$(energy.mean) +/- $(energy.sem) eV, max_occupancy=$max_occ/$capacity, run=$(round(t_run; digits = 1)) s")

commit = get(ENV, "PA_COMMIT") do
    try
        readchomp(`git -C $(pkgdir(PureAdsorb)) rev-parse --short HEAD`)
    catch
        "unknown"
    end
end
host = get(ENV, "PA_HOST", gethostname())
meta = (;
    case, files = spec.files, mole_fractions = spec.y, k_ij = 0.0, pressure_pa = P_pa, temperature_k = T_k,
    fugacity_pa = fug.f, phi = fug.phi, nsys, n_warmup = n_warm, n_production = n_prod, seed, capacity,
    exchange_prob = 0.5, min_cycle_length = 20, ewald_cutoff_A = 12.0, ewald_precision = 1.0e-6,
    backend = backend_name, precision = string(F), gpu, host, julia = string(VERSION), commit, date = string(now()),
)
out = (;
    meta, loading, energy = (; energy.mean, energy.sem), max_occupancy = max_occ, run_s = t_run,
    per_chain = [(; loading = r.loading, loading_err = r.loading_err, energy = r.energy, energy_err = r.energy_err) for r in res],
)
outpath = joinpath(
    @__DIR__, "..", "results",
    "pureadsorb_mixture_$(case)_$(host)_$(backend_name)_$(lowercase(string(F)))_$(Dates.format(now(), "yyyymmdd"))_$(commit)$(isempty(tag) ? "" : "_" * tag).json"
)
mkpath(dirname(outpath))
open(io -> JSON.print(io, out, 2), outpath, "w")
println("wrote $outpath")
