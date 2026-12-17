# Binary GCMC throughput: CO2/N2 15/85 in RUBTAK 3x3x3, 298.15 K, 1 bar, k_ij = 0, `nsys` identical
# chains, the default move mix (exchange_prob 0.5), no warmup, no energy audit. A cycle is exactly
# 200 steps (`min_cycle_length` exceeds any occupancy), so wall time against cycle count is a line
# whose slope is the cost of one cycle; the intercept absorbs per-call setup and the first cycles'
# empty-system start. Every point is one timed `run_gcmc!` call after a compile run, as in
# `bench/run_kups_mixture.sh nscale` (which fits the same line to kUPS's process wall times).
#
# `PA_NSYS_LIST` (default "1,8"), `PA_CYCLES` (default "400,1600,3200"), `PA_BACKEND` ("cuda" or "cpu").
# Writes bench/results/pureadsorb_mixture_gcmc_throughput_*.json.
using PureAdsorb, JSON, LinearAlgebra, Dates, KernelAbstractions
BLAS.set_num_threads(1)

backend_name = get(ENV, "PA_BACKEND", "cuda")
nsys_list = parse.(Int, split(get(ENV, "PA_NSYS_LIST", "1,8"), ","))
cycles_list = parse.(Int, split(get(ENV, "PA_CYCLES", "400,1600,3200"), ","))
if backend_name == "cuda"
    using CUDA
    backend = CUDABackend()
    gpu = CUDA.name(CUDA.device())
else
    backend = KernelAbstractions.CPU()
    gpu = ""
end
const STEPS_PER_CYCLE = 200
F = Float64
dir = joinpath(pkgdir(PureAdsorb), "data")
fw = read_cif(joinpath(dir, "RUBTAK.cif"); T = F)
ff = read_forcefield(joinpath(dir, "trappe.yaml"); T = F)
gl = [read_guest(joinpath(dir, f), ff; T = F) for f in ("co2.yaml", "n2.yaml")]
gs = Guests(gl...)
sc = replicate(fw, (3, 3, 3))
ewald = EwaldParams(cutoff = F(12), precision = F(1.0e-6))
fug = peng_robinson_fugacity(1.0e5, 298.15, [g.tc for g in gl], [g.pc for g in gl], [g.omega for g in gl], [0.15, 0.85], zeros(2, 2))

function timed(nsys, cycles)
    b = FrameworkBatch(fill(sc, nsys), ff, gs, ewald)
    st = SystemState(b, gs, zeros(Int, 2, nsys), ff; T = 298.15, seed = 42, capacities = fill(400, nsys))
    return @elapsed run_gcmc!(
        b, st, gs, ff; T = 298.15, n_warmup = 0, n_production = cycles, n_audit = typemax(Int), step_trans = fill(0.3, nsys),
        step_rot = fill(0.3, nsys), fugacity = repeat(fug.f, 1, nsys), exchange_prob = 0.5,
        min_cycle_length = STEPS_PER_CYCLE, seed = 42, nblocks = 10, backend
    )
end

samples = Any[]
fits = Any[]
for nsys in nsys_list
    timed(nsys, 20)   # compile
    ts = Float64[]
    for c in cycles_list
        t = timed(nsys, c)
        println("nsys=$nsys cycles=$c wall=$(round(t; digits = 2)) s"); flush(stdout)
        push!(samples, (; nsys, cycles = c, wall_s = t)); push!(ts, t)
    end
    X = [ones(length(cycles_list)) Float64.(cycles_list)]
    intercept, slope = X \ ts
    push!(fits, (; nsys, intercept_s = intercept, s_per_cycle = slope, steps_per_s_per_chain = STEPS_PER_CYCLE / slope, chain_steps_per_s = STEPS_PER_CYCLE * nsys / slope))
    println(fits[end])
end
commit = try
    readchomp(`git -C $(pkgdir(PureAdsorb)) rev-parse --short HEAD`)
catch
    "unknown"
end
host = get(ENV, "PA_HOST", gethostname())
meta = (;
    host, gpu, backend = backend_name, precision = "f64", julia = string(VERSION), commit, date = string(now()), steps_per_cycle = STEPS_PER_CYCLE,
    config = "CO2/N2 15/85, RUBTAK 3x3x3, 298.15 K, 1e5 Pa, k_ij = 0, exchange_prob 0.5, no warmup, no audit, min_cycle_length $STEPS_PER_CYCLE",
)
outpath = joinpath(@__DIR__, "..", "results", "pureadsorb_mixture_gcmc_throughput_$(host)_$(backend_name)_f64_$(Dates.format(now(), "yyyymmdd"))_$commit.json")
open(io -> JSON.print(io, (; meta, samples, fits), 2), outpath, "w")
println("wrote $outpath")
