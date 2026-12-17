@testsnippet MixtureMoves begin
    using StaticArrays, LinearAlgebra, Random, Statistics

    datadir = joinpath(pkgdir(PureAdsorb), "data")
    kT298 = PureAdsorb.KB * 298.15

    # Two species with every interaction exactly zero (one LJ type with epsilon = 0, zero charges, no
    # tail correction): the grand-canonical distribution is an independent Poisson per species with
    # mean f_s V / kT. Species 2 has two sites, so species 1 is padded.
    function ideal_mixture(nsys; L = 20.0, capacity = 40)
        cell = SMatrix{3, 3, Float64}(L * I)
        fw = PureAdsorb.Framework{Float64}(cell, [SVector(0.5, 0.5, 0.5)], ["X1"], ["X"], [0.0])
        ff = PureAdsorb.ForceField(["X_"], [1.0], [0.0]; cutoff = 8.0, tail = false)
        a = PureAdsorb.Guest(SVector{1}(SVector(0.0, 0.0, 0.0)), SVector(1), SVector(0.0), 1.0, 1.0, 0.0)
        b = PureAdsorb.Guest(SVector{2}(SVector(0.0, 0.0, 0.3), SVector(0.0, 0.0, -0.3)), SVector(1, 1), SVector(0.0, 0.0), 1.0, 1.0, 0.0)
        gs = Guests(a, b)
        batch = FrameworkBatch(fill(fw, nsys), ff, gs, EwaldParams(cutoff = 8.0, precision = 1.0e-6))
        st = SystemState(batch, gs, zeros(Int, 2, nsys), ff; T = 298.15, seed = 11, capacities = fill(capacity, nsys))
        return batch, st, gs, ff, L^3
    end

    function rubtak_mixture(files, ncounts, capacity; nsys = 1, seed = 5)
        fw = read_cif(joinpath(datadir, "RUBTAK.cif"); T = Float64)
        ff = read_forcefield(joinpath(datadir, "trappe.yaml"))
        gl = [read_guest(joinpath(datadir, f), ff) for f in files]
        sc = replicate(fw, (3, 3, 3))
        gs = Guests(gl...)
        b = FrameworkBatch(fill(sc, nsys), ff, gs, EwaldParams(cutoff = 12.0, precision = 1.0e-6))
        st = SystemState(b, gs, repeat(reshape(collect(ncounts), length(gl), 1), 1, nsys), ff; T = 298.15, seed, capacities = fill(capacity, nsys))
        return b, st, gs, gl, ff, sc
    end

    # Runs mixed exchange on `backend` for the `ideal_mixture` system and tests each species' count
    # against its Poisson mean.
    function poisson_exchange_check(backend)
        nsys = 32
        batch, st, gs, ff, V = ideal_mixture(nsys)
        λ = [4.0, 9.0]
        # fugacity in Pa such that f_s V / kT = λ_s after the Pa -> eV/Å^3 conversion
        fug = repeat(reshape(λ .* kT298 ./ (V * PureAdsorb.PASCAL), 2, 1), 1, nsys)
        p, q = PureAdsorb.exchange_constant_coeffs(ff, batch, gs)
        @test iszero(p) && iszero(q)
        cg = PureAdsorb.compact_guests(batch, gs)
        db = PureAdsorb.adapt(backend, batch)
        dst = PureAdsorb.adapt(backend, st)
        dp = PureAdsorb.adapt(backend, p); dq = PureAdsorb.adapt(backend, q)
        ws = MixtureWorkspace(Float64, nsys, 1; backend)
        rng = Xoshiro(3)
        n1 = Vector{Vector{Int}}(); n2 = Vector{Vector{Int}}()
        for it in 1:16000
            PureAdsorb.mc_exchange!(rng, ws, db, dst, cg, dp, dq, fug, kT298; backend, groupsize = 8, nblocks_per_chain = 1)
            if it > 1000 && iszero(it % 8)
                counts = Array(dst.counts)
                push!(n1, Int.(counts[1, :])); push!(n2, Int.(counts[2, :]))
            end
        end
        N1 = reduce(hcat, n1); N2 = reduce(hcat, n2)      # nsys x nsamples
        # The chains share one insert/delete coin per launch, so they fluctuate together in time: the
        # standard error comes from block means over time of the replica average, not from the replicas.
        function blockse(N, nb = 20)
            m = vec(mean(N; dims = 1))
            len = length(m) ÷ nb
            return std([mean(view(m, ((b - 1) * len + 1):(b * len))) for b in 1:nb]) / sqrt(nb)
        end
        for (s, N) in ((1, N1), (2, N2))
            @test abs(mean(N) - λ[s]) < 4 * blockse(N)
            @test abs(var(N) / mean(N) - 1) < 0.15            # Poisson: variance equals mean
        end
        @test abs(var(N1 .+ N2) / sum(λ) - 1) < 0.25          # independent species: variances add
        return nothing
    end
end

@testitem "a deleted species with no molecules is rejected and the RNG counter still advances" setup = [MixtureMoves] begin
    b, st, gs, gl, ff, sc = rubtak_mixture(["co2.yaml", "n2.yaml"], [0, 3], 8)
    cg = PureAdsorb.compact_guests(b, gs)
    p, q = PureAdsorb.exchange_constant_coeffs(ff, b, gs)
    ws = MixtureWorkspace(Float64, 1, 1)
    fug = fill(1.0e3, 2, 1)
    absent = Ref(0)
    for _ in 1:60
        i, s, Ns, _ = PureAdsorb.select_delete_mix(
            1, st.guest_offsets, st.occupancy, st.slot_species, st.counts, st.rng_seed, st.rng_counter, length(st.refpoints), Val(2)
        )
        counter = st.rng_counter[1]
        before = (copy(st.counts), copy(st.slot_species), copy(st.refpoints), st.energy[1], copy(st.Sk))
        PureAdsorb.mc_delete!(ws, b, st, cg, p, q, fug, kT298; groupsize = 16, nblocks_per_chain = 1)
        @test st.rng_counter[1] == counter + 1
        if iszero(Ns)
            absent[] += 1
            @test s == 1
            @test (st.counts, st.slot_species, st.refpoints, st.energy[1], st.Sk) == before
        end
        st.counts == before[1] || break   # stop once a real deletion changed the species mix
    end
    @test absent[] >= 1
end

@testitem "mixed exchange samples independent Poisson counts for non-interacting species" setup = [MixtureMoves] begin
    using KernelAbstractions
    poisson_exchange_check(KernelAbstractions.CPU())
end

@testitem "mixed exchange samples independent Poisson counts for non-interacting species on CUDA" tags = [:gpu] setup = [MixtureMoves] begin
    using KernelAbstractions
    backend = nothing
    if !isnothing(Base.find_package("CUDA"))
        @eval using CUDA
        CUDA.functional() && (backend = CUDABackend())
    end
    isnothing(backend) && error("no functional CUDA backend; this item must run on a GPU host")
    poisson_exchange_check(backend)
end

@testitem "two identical species reproduce the single-species GCMC statistically" setup = [MixtureMoves] begin
    nsys = 4
    fw = read_cif(joinpath(datadir, "RUBTAK.cif"))
    ff = read_forcefield(joinpath(datadir, "trappe.yaml"))
    co2 = read_guest(joinpath(datadir, "co2.yaml"), ff)
    sc = replicate(fw, (3, 3, 3))
    ewald = EwaldParams(cutoff = 12.0, precision = 1.0e-6)
    f = peng_robinson_fugacity(5.0e3, 298.15, co2).f
    kw = (;
        T = 298.15, n_warmup = 150, n_production = 400, n_audit = 25, step_trans = fill(0.3, nsys), step_rot = fill(0.1, nsys),
        min_cycle_length = 10,
    )

    b1 = FrameworkBatch(fill(sc, nsys), ff, co2, ewald; fullk = true)
    s1 = SystemState(b1, co2, zeros(Int, nsys), ff; T = 298.15, seed = 1, capacities = fill(80, nsys))
    r1 = run_gcmc!(b1, s1, co2, ff; kw..., fugacity = fill(f, nsys), seed = 2)

    gs = Guests(co2, co2)
    b2 = FrameworkBatch(fill(sc, nsys), ff, gs, ewald)
    s2 = SystemState(b2, gs, zeros(Int, 2, nsys), ff; T = 298.15, seed = 3, capacities = fill(80, nsys))
    r2 = run_gcmc!(b2, s2, gs, ff; kw..., fugacity = fill(f / 2, 2, nsys), seed = 4)   # y = (1/2, 1/2)

    tot1 = [r.loading for r in r1]; e1 = [r.loading_err for r in r1]
    tot2 = [sum(r.loading) for r in r2]; e2 = [sqrt(sum(abs2, r.loading_err)) for r in r2]
    se = sqrt(sum(abs2, e1) + sum(abs2, e2)) / nsys
    @test abs(mean(tot1) - mean(tot2)) < 4 * se
    d = [r.loading[1] - r.loading[2] for r in r2]
    sed = sqrt(sum(sum(abs2, r.loading_err) for r in r2)) / nsys
    @test abs(mean(d)) < 4 * sed
    @test all(r -> r.max_occupancy < r.capacity, r2)
    @test mean(tot1) > 3   # the comparison is made at a non-trivial loading
end

@testitem "the energy audit passes after a long mixed CO2/N2 run and catches corrupted species state" setup = [MixtureMoves] begin
    b, st, gs, gl, ff, sc = rubtak_mixture(["co2.yaml", "n2.yaml"], [0, 0], 60; nsys = 2)
    f = peng_robinson_fugacity(
        1.0e5, 298.15, [gl[1].tc, gl[2].tc], [gl[1].pc, gl[2].pc], [gl[1].omega, gl[2].omega], [0.15, 0.85], zeros(2, 2)
    ).f
    res = run_gcmc!(
        b, st, gs, ff; T = 298.15, n_warmup = 100, n_production = 300, n_audit = 10, step_trans = [0.3, 0.3], step_rot = [0.1, 0.1],
        fugacity = repeat(f, 1, 2), seed = 8, min_cycle_length = 15
    )
    @test all(r -> all(>(0), r.loading), res)    # both species adsorb
    for n in 1:2
        PureAdsorb.audit_energy!(b, st, gs, ff, n, 1; tol = 1.0e-6, sk_tol = 1.0e-8)
        @test st.counts[:, n] == [count(==(s), view(st.slot_species, PureAdsorb.guest_range(st, n))) for s in 1:2]
    end

    n = 1
    live = PureAdsorb.guest_range(st, n)
    saved = copy(st.slot_species)
    st.slot_species[first(live)] = 3 - st.slot_species[first(live)]      # swap one molecule's species
    @test_throws "disagree with the slot species histogram" PureAdsorb.audit_energy!(b, st, gs, ff, n, 1)
    copyto!(st.slot_species, saved)
    st.counts[1, n] += 1
    @test_throws "disagree with the slot species histogram" PureAdsorb.audit_energy!(b, st, gs, ff, n, 1)
    st.counts[1, n] -= 1
    st.slot_species[last(live) + 1] = 1
    @test_throws "unoccupied slot" PureAdsorb.audit_energy!(b, st, gs, ff, n, 1)
    st.slot_species[last(live) + 1] = 0
    st.energy[n] += 1.0e-3
    @test_throws "accumulated" PureAdsorb.audit_energy!(b, st, gs, ff, n, 1; tol = 1.0e-9)
end

@testitem "S = 1 results are unchanged by the multi-species layer" begin
    # Values recorded from the single-species code before it gained species fields; the kernels that
    # run for a `Guest` are unchanged, so these agree to rounding.
    dir = joinpath(pkgdir(PureAdsorb), "data")
    fw = read_cif(joinpath(dir, "RUBTAK.cif"))
    ff = read_forcefield(joinpath(dir, "trappe.yaml"))
    g = read_guest(joinpath(dir, "co2.yaml"), ff)
    sc = replicate(fw, (3, 3, 3))
    b = FrameworkBatch(fill(sc, 2), ff, g, EwaldParams(cutoff = 12.0, precision = 1.0e-6); fullk = true)
    st = SystemState(b, g, [2, 2], ff; T = 298.15, seed = 7, capacities = [30, 30])
    f = peng_robinson_fugacity(1.0e5, 298.15, g)
    res = run_gcmc!(
        b, st, g, ff; T = 298.15, n_warmup = 10, n_production = 20, n_audit = 5, step_trans = [0.3, 0.3], step_rot = [0.1, 0.1],
        fugacity = [f.f, f.f], seed = 11, min_cycle_length = 10
    )
    @test res[1].loading == 5.95 && res[1].max_occupancy == 8
    @test res[1].energy ≈ -1.0972364344530157 rtol = 1.0e-10
    @test res[1].energy_err ≈ 0.04929951854304693 rtol = 1.0e-9
    @test res[1].q_st ≈ 0.18928819097502228 rtol = 1.0e-9
    @test st.occupancy == [8, 3] && st.rng_counter == UInt64[300, 300]
    @test st.energy ≈ [-1.3656920919178839, -0.622205241479722] rtol = 1.0e-10
    @test st.refpoints[1] ≈ [51.65566458088234, 26.087589943721706, 22.32887011271338] rtol = 1.0e-10
    @test st.nspecies == 1 && isempty(st.slot_species)
end
