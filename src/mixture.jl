# Several rigid guest species in one batch. A single-species run uses `Guest{T,N}` and the kernels
# in `guest.jl`/`moves.jl` unchanged; everything here is selected by the `Guests` argument type, so
# a single-species run never executes, or pays for, any of it.

"""
    Guests{T, N, S}

`S >= 2` rigid guest species padded to a common site count `N`: `templates[s]` is species `s`
as a `Guest{T,N}` whose sites beyond `nsites[s]` sit at the molecule's reference point with zero
charge and the padding LJ type (`0` in force-field indexing; `compact_guests` maps it to the
batch's non-interacting padding type). A padding site therefore adds exactly zero to every
Lennard-Jones, Coulomb and structure-factor sum, which lets one kernel treat every species
as an `N`-site molecule. The species index is the position in the argument list. A single species
uses a plain `Guest`.
"""
struct Guests{T, N, S}
    templates::SVector{S, Guest{T, N}}
    nsites::SVector{S, Int}
end

function Guests(guests::Guest{T}...) where {T}
    S = length(guests)
    S >= 2 || throw(ArgumentError("Guests needs at least two species; use a plain Guest for one"))
    N = maximum(g -> length(g.sites), guests)
    pad(g::Guest{T, M}) where {M} = Guest{T, N}(
        SVector{N}(ntuple(i -> i <= M ? g.sites[i] : zero(SVector{3, T}), N)),
        SVector{N}(ntuple(i -> i <= M ? g.types[i] : 0, N)),
        SVector{N}(ntuple(i -> i <= M ? g.charges[i] : zero(T), N)),
        g.tc, g.pc, g.omega
    )
    return Guests{T, N, S}(SVector{S}(map(pad, guests)), SVector{S}(map(g -> length(g.sites), guests)))
end

nspecies(::Guests{T, N, S}) where {T, N, S} = S

"""
    species_guest(guests, s) -> Guest

Species `s` without padding: a `Guest{T, nsites[s]}`. Host-side only (the site count is not a
compile-time constant of `guests`).
"""
function species_guest(guests::Guests{T}, s::Integer) where {T}
    m = guests.nsites[s]
    g = guests.templates[s]
    return Guest{T, m}(
        SVector{m}(g.sites[1:m]), SVector{m}(g.types[1:m]), SVector{m}(g.charges[1:m]), g.tc, g.pc, g.omega
    )
end

"""
    compact_guests(batch, guests) -> Guests

`guests` with every site type reindexed to `batch`'s compact LJ type, and the padding type mapped
to the last row of `batch.sigma`/`batch.epsilon` (`σ = 1`, `ε = 0`), which `FrameworkBatch(fws, ff,
guests, ewald)` appends. `batch` must be host-resident.
"""
function compact_guests(batch::FrameworkBatch{T}, guests::Guests{T, N, S}) where {T, N, S}
    batch.nspecies == S || throw(ArgumentError("batch was built for $(batch.nspecies) species, guests has $S"))
    padtype = size(batch.sigma, 1)
    function compact(t)
        iszero(t) && return padtype
        i = searchsortedfirst(batch.compact_to_orig, t)
        (i <= length(batch.compact_to_orig) && batch.compact_to_orig[i] == t) ||
            throw(ArgumentError("guest LJ type $t is not in the batch's type set $(batch.compact_to_orig)"))
        return i
    end
    tpl = map(guests.templates) do g
        Guest{T, N}(g.sites, map(compact, g.types), g.charges, g.tc, g.pc, g.omega)
    end
    return Guests{T, N, S}(tpl, guests.nsites)
end

"""
    FrameworkBatch(fws, ff, guests::Guests, ewald; cellwidth = 2) -> FrameworkBatch

A batch for a mixture. Host tables, k-vectors (always the full set, as guests are mobile) and the
compact LJ type set are shared by every species; `sigma`/`epsilon` gain one extra row and column,
the non-interacting padding type. The guest-specific tables the single-guest entry points read
(`kmin`, `constant_offset`, `self_term_halfrange`, `guest_*_orig`) describe species 1 only, and
those entry points refuse a batch with `nspecies > 1`; `bs` is the elementwise maximum over
species. Build time is that of one single-species batch per species.
"""
function FrameworkBatch(
        fws::AbstractVector{<:Framework{T}}, ff::ForceField{T}, guests::Guests{T, N, S}, ewald::EwaldParams{T};
        cellwidth = 2
    ) where {T, N, S}
    species = [species_guest(guests, s) for s in 1:S]
    alltypes = Int32.(sort(unique(reduce(vcat, [collect(g.types) for g in species]))))
    bs = [_framework_batch(fws, ff, g, ewald, cellwidth, true, alltypes, true) for g in species]
    b = bs[1]
    all(x -> x.compact_to_orig == b.compact_to_orig, bs) || error("species batches disagree on the compact type set")
    n = length(b.compact_to_orig)
    padmat(M, v) = [M fill(v, n); fill(v, 1, n) v]
    fields = Any[getfield(b, i) for i in 1:fieldcount(FrameworkBatch)]
    fields[_fieldindex(:sigma)] = padmat(b.sigma, one(T))
    fields[_fieldindex(:epsilon)] = padmat(b.epsilon, zero(T))
    fields[_fieldindex(:bs)] = max.((x.bs for x in bs)...)
    fields[_fieldindex(:nspecies)] = S
    return FrameworkBatch(fields...)
end

_fieldindex(name::Symbol) = findfirst(==(name), fieldnames(FrameworkBatch))::Int

# Lennard-Jones plus real-space Coulomb energy between two molecules' absolute site positions;
# `ta`/`qa` and `tb`/`qb` are the compact types and charges of the molecules' own species.
# `guest_pair_realspace_energy` is the same sum for two molecules of one species.
function guest_pair_realspace_energy_mix(
        sites_a::SVector{N, SVector{3, T}}, ta::SVector{N, Int}, qa::SVector{N, T},
        sites_b::SVector{N, SVector{3, T}}, tb::SVector{N, Int}, qb::SVector{N, T},
        sigma, epsilon, cutoff::T, ewald_cutoff::T, A, invA, alpha::T
    ) where {N, T}
    rc_lj2 = cutoff * cutoff
    rc_ew2 = ewald_cutoff * ewald_cutoff
    E_lj = zero(T); E_sr = zero(T)
    for a in 1:N, b in 1:N
        Δ = minimum_image(A, invA, sites_a[a] - sites_b[b])
        r2 = dot(Δ, Δ)
        (r2 < rc_lj2 || r2 < rc_ew2) || continue
        if r2 < rc_lj2
            E_lj += lj_pair_energy(r2, sigma[ta[a], tb[b]], epsilon[ta[a], tb[b]])
        end
        if r2 < rc_ew2
            r = sqrt(r2)
            E_sr += qa[a] * qb[b] * pair_erfc_dev(alpha * r) / r
        end
    end
    return E_lj, E_sr
end

# Species template of slot `i`.
slot_template(guests::Guests, slot_species, i) = guests.templates[slot_species[i]]

function guest_site_positions_charges_mix(guests::Guests{F, N}, slot_species, refpoints, orientations, gr) where {F, N}
    pos = Vector{SVector{3, F}}(undef, length(gr) * N)
    q = Vector{F}(undef, length(gr) * N)
    idx = 0
    for i in gr
        tpl = slot_template(guests, slot_species, i)
        for s in 1:N
            idx += 1
            pos[idx] = refpoints[i] + rotate(orientations[i], tpl.sites[s])
            q[idx] = tpl.charges[s]
        end
    end
    return pos, q
end

# Host-guest energies above this many kT, at a candidate initial pose, count as overlapping the host.
const PLACEMENT_KT_LIMIT = 100

"""
    SystemState(batch::FrameworkBatch{F}, guests::Guests{F,N,S}, ncounts::AbstractMatrix{<:Integer},
                ff::ForceField{F}; T, seed = 0, backend = CPU(), capacities) -> SystemState

A mixture state: `ncounts[s, n]` initial molecules of species `s` in system `n`, one shared
capacity per system (`capacities`, default the initial total). Slots are filled species by species
in index order. Each initial pose is redrawn until its host-guest real-space energy is finite and
below `$(PLACEMENT_KT_LIMIT)` kT, evaluated on the host (`backend` is accepted for symmetry with the
single-species method and unused); guest-guest overlap is not checked. See `SystemState` for the
species fields.
"""
function SystemState(
        batch::FrameworkBatch{F}, guests::Guests{F, N, S}, ncounts::AbstractMatrix{<:Integer}, ff::ForceField{F};
        T, seed::Integer = 0, backend = CPU(),
        capacities::AbstractVector{<:Integer} = vec(sum(ncounts; dims = 1))
    ) where {F, N, S}
    batch.nspecies == S || throw(ArgumentError("batch was built for $(batch.nspecies) species, guests has $S"))
    batch.fullk || throw(ArgumentError("SystemState needs a FrameworkBatch built with fullk=true"))
    nsys = batch.nsys
    size(ncounts) == (S, nsys) || throw(DimensionMismatch("ncounts must be $S x $nsys (species x systems), got $(size(ncounts))"))
    length(capacities) == nsys || throw(DimensionMismatch("capacities must have one entry per system (nsys=$nsys)"))
    all(>=(0), ncounts) || throw(ArgumentError("ncounts must be non-negative"))
    total = vec(sum(ncounts; dims = 1))
    all(total .<= capacities) || throw(ArgumentError("capacities must be >= the total initial count in every system"))

    cg = compact_guests(batch, guests)
    guest_offsets = Vector{Int32}(undef, nsys + 1)
    guest_offsets[1] = 0
    for n in 1:nsys
        guest_offsets[n + 1] = guest_offsets[n] + Int32(capacities[n])
    end
    ntot = Int(guest_offsets[end])
    kT = F(KB * ustrip_maybe(u"K", T))
    rng = Xoshiro(seed)
    refpoints = fill(zero(SVector{3, F}), ntot)
    orientations = fill(SVector{4, F}(0, 0, 0, 1), ntot)
    slot_species = zeros(Int8, ntot)
    host_energy = zeros(F, ntot)
    for n in 1:nsys
        fw = batch.framework_of[n]
        a0 = batch.atom_offsets[fw]; natoms = batch.atom_offsets[fw + 1] - a0
        A = batch.cells[fw]; invA = batch.invcells[fw]; alpha = batch.alphas[fw]
        slot = guest_offsets[n]
        for s in 1:S, _ in 1:ncounts[s, n]
            slot += 1
            tpl = cg.templates[s]
            for round in 1:MAX_PLACEMENT_ROUNDS
                pos = A * rand(rng, SVector{3, F})
                q = shoemake_quaternion(rng, F)
                e = host_guest_realspace_energy(
                    pos, q, tpl, batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff,
                    batch.positions, batch.types, batch.charges, a0, natoms, A, invA, alpha
                )
                if isfinite(e) && e < PLACEMENT_KT_LIMIT * kT
                    refpoints[slot] = pos; orientations[slot] = q; host_energy[slot] = e
                    break
                end
                round == MAX_PLACEMENT_ROUNDS && throw(
                    ArgumentError("initial placement of species $s in system $n did not clear the host in $MAX_PLACEMENT_ROUNDS draws")
                )
            end
            slot_species[slot] = s
        end
    end
    counts = Matrix{Int32}(ncounts)
    occupancy = Vector{Int32}(total)

    k_offsets = Vector{Int32}(undef, nsys + 1)
    k_offsets[1] = 0
    for n in 1:nsys
        k_offsets[n + 1] = k_offsets[n] + Int32(length(batch_kvec_range(batch, n)))
    end
    Sk = Vector{Complex{F}}(undef, k_offsets[end])
    for n in 1:nsys
        kr = (k_offsets[n] + 1):k_offsets[n + 1]
        krb = batch_kvec_range(batch, n)
        Sk[kr] .= view(batch.Shost, krb)
        gr = (guest_offsets[n] + 1):(guest_offsets[n] + occupancy[n])
        (isempty(kr) || isempty(gr)) && continue
        sitepos, siteq = guest_site_positions_charges_mix(cg, slot_species, refpoints, orientations, gr)
        Sk[kr] .+= structure_factor(view(batch.ks, krb), sitepos, siteq)
    end
    st = SystemState(
        guest_offsets, occupancy, refpoints, orientations, k_offsets, Sk, zeros(F, length(Sk)), zeros(F, nsys),
        zeros(F, nsys), host_energy, [splitmix64(UInt64(seed), UInt64(n)) for n in 1:nsys], zeros(UInt64, nsys),
        fill(zero(SVector{NMOVETYPES, Int32}), nsys), fill(zero(SVector{NMOVETYPES, Int32}), nsys), nsys,
        slot_species, counts, S
    )
    for n in 1:nsys
        st.energy[n] = total_energy(batch, st, guests, ff, n)
    end
    return st
end

# Pose-independent energy of a system holding `counts[s]` molecules of each species: every
# molecule's self and intramolecular-exclusion terms, the guest tail correction (quadratic in the
# per-LJ-type totals, host-guest cross terms included) and the net-charge correction. The
# insertion/deletion constants are differences of this function.
function mixture_constant_energy(ff::ForceField{T}, batch::FrameworkBatch{T}, guests::Guests{T, N, S}, n::Integer, counts) where {T, N, S}
    fw = batch.framework_of[n]
    a0 = batch.atom_offsets[fw]; natoms = batch.atom_offsets[fw + 1] - a0
    V = batch.volumes[fw]; alpha = batch.alphas[fw]
    host_counts = zeros(Int, length(ff.names))
    for j in (a0 + 1):(a0 + natoms)
        host_counts[batch.compact_to_orig[batch.types[j]]] += 1
    end
    Qh = sum(view(batch.charges, (a0 + 1):(a0 + natoms)))
    gcounts = zeros(Int, length(ff.names))
    Q = Qh
    E = zero(T)
    for s in 1:S
        g = species_guest(guests, s)
        gself, gexcl = guest_self_terms(g, alpha, batch.ewald_cutoff)
        E += counts[s] * T(KE) * (gself + gexcl)
        for t in g.types
            gcounts[t] += counts[s]
        end
        Q += counts[s] * sum(g.charges)
    end
    E += tail_delta(ff, host_counts, gcounts, V)
    E += -T(KE) * T(π) / (2 * V * alpha^2) * (Q^2 - Qh^2)
    return E
end

"""
    total_energy(batch, state, guests::Guests, ff, n) -> energy

`total_energy` for a mixture: the same terms as the single-species method, with every slot's
sites, types and charges taken from its own species, the tail correction summed over all species
pairs and the net charge over all species.
"""
total_energy(batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T}, ff::ForceField{T}, n::Integer) where {T} =
    first(total_energy_and_scale(batch, state, guests, ff, n))

total_energy(batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T}, ff::ForceField{T}) where {T} =
    [total_energy(batch, state, guests, ff, n) for n in 1:batch.nsys]

# `(energy, scale)`: `scale` is the sum of the magnitudes of the host-guest, guest-guest and
# reciprocal terms, the quantity the rounding error of the sum scales with.
function total_energy_and_scale(batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T, N, S}, ff::ForceField{T}, n::Integer) where {T, N, S}
    state.nspecies == S || throw(ArgumentError("state holds $(state.nspecies) species, guests has $S"))
    cg = compact_guests(batch, guests)
    gr = guest_range(state, n)
    kr = kvec_range(state, n)
    krb = batch_kvec_range(batch, n)
    fw = batch.framework_of[n]
    A = batch.cells[fw]; invA = batch.invcells[fw]; alpha = batch.alphas[fw]
    a0 = batch.atom_offsets[fw]; natoms = batch.atom_offsets[fw + 1] - a0
    sp = state.slot_species

    E = zero(T); scale = zero(T)
    for i in gr
        e = host_guest_realspace_energy(
            state.refpoints[i], state.orientations[i], slot_template(cg, sp, i), batch.sigma, batch.epsilon, batch.cutoff,
            batch.ewald_cutoff, batch.positions, batch.types, batch.charges, a0, natoms, A, invA, alpha
        )
        E += e; scale += abs(e)
    end
    for i in gr
        ti = slot_template(cg, sp, i)
        sites_i = guest_sites_at(ti, state.refpoints[i], state.orientations[i])
        for j in gr
            j > i || continue
            tj = slot_template(cg, sp, j)
            sites_j = guest_sites_at(tj, state.refpoints[j], state.orientations[j])
            lj, sr = guest_pair_realspace_energy_mix(
                sites_i, ti.types, ti.charges, sites_j, tj.types, tj.charges, batch.sigma, batch.epsilon,
                batch.cutoff, batch.ewald_cutoff, A, invA, alpha
            )
            e = lj + T(KE) * sr
            E += e; scale += abs(e)
        end
    end
    er = total_reciprocal_energy(view(batch.kprefactor, krb), view(state.Sk, kr), view(batch.Shost, krb))
    E += er; scale += abs(er)

    counts = [count(==(s), view(sp, gr)) for s in 1:S]
    E += mixture_constant_energy(ff, batch, guests, n, counts)
    return E, scale
end
