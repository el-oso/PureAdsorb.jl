@testsnippet IdealGasBox begin
    using StaticArrays, LinearAlgebra
    # Interaction-free guests: the grand-canonical mean occupancy is exactly λ = f V / kT.
    F = Float64
    V = F(61_457)
    kT = PureAdsorb.KB * F(298.15)
    fugacity_for(λ) = λ * kT / V / PureAdsorb.PASCAL
    cell = SMatrix{3, 3, F}(cbrt(V) * I)
    fw = PureAdsorb.Framework{F}(cell, [SVector(F(0.5), F(0.5), F(0.5))], ["X1"], ["X"], [F(0)])
    ff = PureAdsorb.ForceField(["X_"], [F(1)], [F(0)]; cutoff = F(8), tail = false)
    g = PureAdsorb.Guest(SVector{1}(SVector(F(0), F(0), F(0))), SVector(1), SVector(F(0)), F(1), F(1), F(0))
    ewald = EwaldParams(cutoff = F(8), precision = F(1.0e-6))
    mean_se(x) = (m = sum(x) / length(x); (m, sqrt(sum(abs2, x .- m) / (length(x) - 1) / length(x))))
end

@testitem "run_gcmc! samples the single-species ideal-gas Poisson mean" setup = [IdealGasBox] begin
    λ = 1.5
    n = 4
    b = FrameworkBatch(fill(fw, n), ff, g, ewald; fullk = true)
    st = SystemState(b, g, zeros(Int, n), ff; T = 298.15, seed = 5, capacities = fill(40, n))
    res = run_gcmc!(
        b, st, g, ff; T = 298.15, n_warmup = 200, n_production = 800, n_audit = 100_000,
        step_trans = fill(0.3, n), step_rot = fill(0.3, n), fugacity = fill(fugacity_for(λ), n),
        exchange_prob = 1.0, seed = 3, nblocks = 10, nblocks_per_chain = 1
    )
    m, se = mean_se([r.loading for r in res])
    @test abs(m - λ) < 5 * se + 0.01
end

@testitem "run_gcmc! samples each species' ideal-gas Poisson mean in a mixture" setup = [IdealGasBox] begin
    λ = [1.5, 0.75]
    n = 4
    gs = Guests(g, g)
    b = FrameworkBatch(fill(fw, n), ff, gs, ewald)
    st = SystemState(b, gs, zeros(Int, 2, n), ff; T = 298.15, seed = 5, capacities = fill(40, n))
    res = run_gcmc!(
        b, st, gs, ff; T = 298.15, n_warmup = 200, n_production = 800, n_audit = 100_000,
        step_trans = fill(0.3, n), step_rot = fill(0.3, n), fugacity = repeat(fugacity_for.(λ), 1, n),
        exchange_prob = 1.0, seed = 3, nblocks = 10, nblocks_per_chain = 1
    )
    for s in 1:2
        m, se = mean_se([r.loading[s] for r in res])
        @test abs(m - λ[s]) < 5 * se + 0.01
    end
end

@testitem "run_gcmc! rejects the removed min_cycle_length keyword" setup = [IdealGasBox] begin
    b = FrameworkBatch([fw], ff, g, ewald; fullk = true)
    st = SystemState(b, g, [0], ff; T = 298.15, seed = 5, capacities = [10])
    @test_throws MethodError run_gcmc!(
        b, st, g, ff; T = 298.15, n_warmup = 1, n_production = 1, n_audit = 10,
        step_trans = [0.3], step_rot = [0.3], fugacity = [1.0], min_cycle_length = 5
    )
end
