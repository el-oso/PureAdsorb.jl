@testsnippet MixtureSetup begin
    using StaticArrays, LinearAlgebra, Random

    datadir = joinpath(pkgdir(PureAdsorb), "data")

    function mixture_setup(::Type{F}, guestfiles; ncounts, capacities, seed = 5) where {F}
        fw = read_cif(joinpath(datadir, "RUBTAK.cif"); T = F)
        ff = read_forcefield(joinpath(datadir, "trappe.yaml"); T = F)
        gl = [read_guest(joinpath(datadir, f), ff; T = F) for f in guestfiles]
        sc = replicate(fw, (3, 3, 3))
        ewald = EwaldParams(cutoff = F(12), precision = F(1.0e-6))
        gs = Guests(gl...)
        b = FrameworkBatch([sc], ff, gs, ewald)
        st = SystemState(b, gs, reshape(collect(ncounts), length(gl), 1), ff; T = F(298.15), seed, capacities)
        return b, st, gs, gl, ff, sc, ewald
    end
end

@testitem "read_forcefield accepts a null LJ pair and rejects other malformed entries" begin
    ff = read_forcefield(joinpath(pkgdir(PureAdsorb), "data", "trappe.yaml"))
    m = PureAdsorb.typeindex(ff, "M_n2")
    @test all(iszero, ff.epsilon[m, :])
    @test all(iszero, ff.epsilon[:, m])
    @test iszero(PureAdsorb.tail_coefficient(ff, m, PureAdsorb.typeindex(ff, "N_n2")))

    function ffwith(entry)
        path = tempname() * ".yaml"
        write(path, "cutoff: 12.0\nparameters:\n  A: $entry\n")
        return path
    end
    @test read_forcefield(ffwith("[3.0, 0.01]")).sigma[1, 1] ≈ 3.0
    @test iszero(read_forcefield(ffwith("[null, null]")).epsilon[1, 1])
    for bad in ("[3.0]", "[3.0, null]", "[null, 0.01]", "[3.0, 0.01, 1.0]", "[0.0, 0.01]", "[3.0, -0.01]", "[x, 0.01]", "3.0")
        @test_throws "LJ entry for type A" read_forcefield(ffwith(bad))
    end
end

@testitem "an N2 virtual site keeps its charge in the structure factor and has no LJ" setup = [MixtureSetup] begin
    b, st, gs, gl, ff, sc, ewald = mixture_setup(Float64, ["co2.yaml", "n2.yaml"]; ncounts = [0, 1], capacities = [4])
    n2 = gl[2]
    @test n2.charges == [-0.482, 0.964, -0.482]
    @test iszero(sum(n2.charges))
    # Sk = Shost + the N2's three charged sites, the virtual site included.
    sites = [st.refpoints[1] + PureAdsorb.rotate(st.orientations[1], s) for s in n2.sites]
    full = b.Shost .+ PureAdsorb.structure_factor(b.ks, sites, collect(n2.charges))
    nomid = b.Shost .+ PureAdsorb.structure_factor(b.ks, sites[[1, 3]], collect(n2.charges[[1, 3]]))
    @test st.Sk ≈ full
    @test !(st.Sk ≈ nomid)
    # The virtual site's type is the force field's non-interacting one.
    cg = PureAdsorb.compact_guests(b, gs)
    @test all(iszero, b.epsilon[cg.templates[2].types[2], :])
end

@testitem "padded sites add nothing: a CH4 in a CO2/CH4 mixture equals a single-species CH4" setup = [MixtureSetup] begin
    b, st, gs, gl, ff, sc, ewald = mixture_setup(Float64, ["co2.yaml", "ch4.yaml"]; ncounts = [0, 3], capacities = [6])
    @test gs.nsites == [3, 1]
    @test all(iszero, gs.templates[2].charges[2:3]) && all(iszero, gs.templates[2].types[2:3])
    ch4 = gl[2]
    b1 = FrameworkBatch([sc], ff, ch4, ewald; fullk = true)
    st1 = SystemState(b1, ch4, [3], ff; T = 298.15, seed = 5, capacities = [6])
    st.refpoints .= st1.refpoints
    st.orientations .= st1.orientations
    st.Sk .= b.Shost  # neutral CH4: Sk is the host alone
    @test PureAdsorb.total_energy(b, st, gs, ff, 1) ≈ PureAdsorb.total_energy(b1, st1, ch4, ff, 1) rtol = 1.0e-12
end

@testitem "a mixture of two identical species has the single-species energy for any assignment" setup = [MixtureSetup] begin
    b, st, gs, gl, ff, sc, ewald = mixture_setup(Float64, ["co2.yaml", "co2.yaml"]; ncounts = [2, 2], capacities = [8])
    co2 = gl[1]
    b1 = FrameworkBatch([sc], ff, co2, ewald; fullk = true)
    st1 = SystemState(b1, co2, [4], ff; T = 298.15, seed = 5, capacities = [8])
    st.refpoints .= st1.refpoints
    st.orientations .= st1.orientations
    st.Sk .= st1.Sk
    e1 = PureAdsorb.total_energy(b1, st1, co2, ff, 1)
    @test PureAdsorb.total_energy(b, st, gs, ff, 1) ≈ e1 rtol = 1.0e-12
    st.slot_species[1:4] .= Int8[2, 1, 2, 1]
    @test PureAdsorb.total_energy(b, st, gs, ff, 1) ≈ e1 rtol = 1.0e-12
end

@testitem "mixture state bookkeeping and single-species guards" setup = [MixtureSetup] begin
    b, st, gs, gl, ff, sc, ewald = mixture_setup(Float64, ["co2.yaml", "n2.yaml"]; ncounts = [3, 2], capacities = [10])
    @test st.nspecies == 2 && b.nspecies == 2
    @test st.counts == reshape(Int32[3, 2], 2, 1) && st.occupancy == [5]
    @test st.slot_species == Int8[1, 1, 1, 2, 2, 0, 0, 0, 0, 0]
    @test [PureAdsorb.species_count(st, s, 1) for s in 1:2] == [3, 2]
    @test_throws "needs the species index" PureAdsorb.insert_guest!(st, 1, zero(SVector{3, Float64}), SVector(0.0, 0.0, 0.0, 1.0), 0.0)
    PureAdsorb.delete_guest!(st, 1, 2)
    @test st.counts == reshape(Int32[2, 2], 2, 1) && st.slot_species == Int8[1, 2, 1, 2, 0, 0, 0, 0, 0, 0]
    @test_throws "takes a single-species batch" widom(b, gl[1]; T = 300.0, ninsert = 10)
    @test_throws "takes a single-species batch" SystemState(b, gl[1], [1], ff; T = 300.0)
    @test_throws "ncounts must be 2 x 1" SystemState(b, gs, reshape([1, 2, 3], 3, 1), ff; T = 300.0)

    # a single-species state carries no species arrays
    b1 = FrameworkBatch([sc], ff, gl[1], ewald; fullk = true)
    st1 = SystemState(b1, gl[1], [2], ff; T = 300.0, seed = 1)
    @test st1.nspecies == 1 && b1.nspecies == 1 && isempty(st1.slot_species) && size(st1.counts) == (0, 1)
    @test PureAdsorb.species_count(st1, 1, 1) == 2
end
