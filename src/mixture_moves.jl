# Monte Carlo moves for a mixture state: the NVT moves, species-aware insertion and deletion, the
# energy audit and the GCMC driver. Each is a method of the single-species function selected by the
# `Guests` argument; the single-species kernels are untouched.
#
# Species choice follows kUPS (`docs/superpowers/specs/2026-12-17-kups-mixtures-observables.md`,
# section 3): an insertion draws its species uniformly from 1:S; a deletion draws a species
# uniformly, then a uniformly random molecule of that species. The proposal factors 1/S and 1/N_s
# cancel against the reverse move except through N_s, so the acceptance ratios are the single-species
# ones with the per-species count and fugacity: insertion `ln(f_s V / (kT (N_s + 1)))`, deletion
# `ln(N_s kT / (f_s V))`. A deletion of a species with no molecule is rejected, and the chain's RNG
# counter advances exactly as for any other attempt.

"""
    MixtureWorkspace

`MoveWorkspace` plus the species (`Int8`) of each chain's moved, inserted or removed molecule, which
the structure-factor update needs.
"""
struct MixtureWorkspace{W, VS}
    base::W
    move_species::VS
end
Adapt.@adapt_structure MixtureWorkspace

MixtureWorkspace(::Type{T}, nsys::Integer, nblocks_max::Integer; backend = CPU()) where {T} =
    MixtureWorkspace(MoveWorkspace(T, nsys, nblocks_max; backend), adapt(backend, zeros(Int8, Int(nsys))))

# Template of species `sp`; an unoccupied slot (species 0) reads species 1, whose result a kernel
# never commits.
@inline species_template(guests::Guests, sp) = guests.templates[max(Int(sp), 1)]

@inline function guest_guest_move_delta_mix(
        guests::Guests{T, N}, slot_species, refpoints, orientations, gr, i::Integer, tpl::Guest{T, N},
        oldpos::SVector{3, T}, oldq::SVector{4, T}, newpos::SVector{3, T}, newq::SVector{4, T},
        sigma, epsilon, cutoff::T, ewald_cutoff::T, A, invA, alpha::T
    ) where {T, N}
    old_sites = guest_sites_at(tpl, oldpos, oldq)
    new_sites = guest_sites_at(tpl, newpos, newq)
    E_lj = zero(T); E_sr = zero(T)
    for j in gr
        j == i && continue
        tj = species_template(guests, slot_species[j])
        other = guest_sites_at(tj, refpoints[j], orientations[j])
        lj_o, sr_o = guest_pair_realspace_energy_mix(
            old_sites, tpl.types, tpl.charges, other, tj.types, tj.charges, sigma, epsilon, cutoff, ewald_cutoff, A, invA, alpha
        )
        lj_n, sr_n = guest_pair_realspace_energy_mix(
            new_sites, tpl.types, tpl.charges, other, tj.types, tj.charges, sigma, epsilon, cutoff, ewald_cutoff, A, invA, alpha
        )
        E_lj += lj_n - lj_o
        E_sr += sr_n - sr_o
    end
    return E_lj + T(KE) * E_sr
end

@inline function guest_pair_realspace_energy_range_mix(
        guests::Guests{T, N}, slot_species, tpl::Guest{T, N}, testpos::SVector{3, T}, testq::SVector{4, T},
        refpoints, orientations, gr, exclude::Integer, sigma, epsilon, cutoff::T, ewald_cutoff::T, A, invA, alpha::T
    ) where {T, N}
    test_sites = guest_sites_at(tpl, testpos, testq)
    E_lj = zero(T); E_sr = zero(T)
    for j in gr
        j == exclude && continue
        tj = species_template(guests, slot_species[j])
        other = guest_sites_at(tj, refpoints[j], orientations[j])
        lj, sr = guest_pair_realspace_energy_mix(
            test_sites, tpl.types, tpl.charges, other, tj.types, tj.charges, sigma, epsilon, cutoff, ewald_cutoff, A, invA, alpha
        )
        E_lj += lj; E_sr += sr
    end
    return E_lj, E_sr
end

# ---------------------------------------------------------------------------------------------
# NVT moves

@kernel function evaluate_move_mix_kernel!(
        partial1, partial2, @Const(refpoints), @Const(orientations), @Const(Sk), @Const(slot_species), batch,
        guests::Guests{T, N, S}, @Const(guest_offsets), @Const(occupancy), @Const(k_offsets), @Const(rng_seed),
        @Const(rng_counter), movetype::Int32, @Const(step_trans), @Const(step_rot), nblocks_per_chain::Int32, ::Val{G}
    ) where {T, N, S, G}
    tid = @index(Local, Linear)
    grp = @index(Group, NTuple)
    b, n = grp[2], grp[3]
    @uniform nsteps = trailing_zeros(G)

    fw = batch.framework_of[n]
    i, oldpos, oldq, newpos, newq, _, _ = select_and_propose(
        n, guest_offsets, occupancy, rng_seed, rng_counter, movetype, step_trans, step_rot, batch.cells[fw], refpoints,
        orientations, length(refpoints)
    )
    tpl = species_template(guests, slot_species[i])

    L = nblocks_per_chain * G
    lane = (b - one(Int32)) * G + tid
    A = batch.cells[fw]
    gr0 = guest_offsets[n]
    a0 = batch.atom_offsets[fw]
    natoms = batch.atom_offsets[fw + 1] - a0
    invA = batch.invcells[fw]; alpha = batch.alphas[fw]
    e_new_partial = host_guest_realspace_energy_range(
        newpos, newq, tpl, batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff,
        batch.positions, batch.types, batch.charges, (a0 + lane):L:(a0 + natoms), A, invA, alpha
    )
    gr_lo = gr0 + one(gr0); gr_hi = gr0 + occupancy[n]
    ΔU_gg_partial = guest_guest_move_delta_mix(
        guests, slot_species, refpoints, orientations, (gr_lo + lane - 1):L:gr_hi, i, tpl, oldpos, oldq, newpos, newq,
        batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff, A, invA, alpha
    )
    kr_lo = k_offsets[n] + one(eltype(k_offsets)); kr_hi = k_offsets[n + 1]
    kr_lo_b = batch.k_offsets[fw] + one(eltype(batch.k_offsets)); kr_hi_b = batch.k_offsets[fw + 1]
    ΔU_recip_partial = reciprocal_move_delta_energy(
        tpl, oldpos, oldq, newpos, newq, view(batch.ks, (kr_lo_b + lane - 1):L:kr_hi_b),
        view(batch.kprefactor, (kr_lo_b + lane - 1):L:kr_hi_b), view(Sk, (kr_lo + lane - 1):L:kr_hi)
    )

    buf1 = @localmem T (G,)
    buf2 = @localmem T (G,)
    buf1[tid] = e_new_partial
    buf2[tid] = ΔU_gg_partial + ΔU_recip_partial
    @synchronize()
    for step in 1:nsteps
        stride = G >> step
        if tid <= stride
            buf1[tid] += buf1[tid + stride]
            buf2[tid] += buf2[tid + stride]
        end
        @synchronize()
    end
    grp2 = @index(Group, NTuple)
    b2, n2 = grp2[2], grp2[3]
    tid == 1 && (partial1[b2, n2] = buf1[1]; partial2[b2, n2] = buf2[1])
end

# `decide_move_kernel!` plus the moved molecule's species for `apply_sk_mix_kernel!`.
@kernel function decide_move_mix_kernel!(
        refpoints, orientations, host_energy, energy, energy_abs_accum, rng_counter, accepted, attempted, accept_flag,
        move_species, move_oldpos, move_oldq, move_newpos, move_newq, @Const(partial1), @Const(partial2), batch,
        @Const(slot_species), @Const(guest_offsets), @Const(occupancy), @Const(rng_seed), movetype::Int32,
        @Const(step_trans), @Const(step_rot), kT::T, nblocks_per_chain::Int32
    ) where {T}
    n = @index(Global, Linear)
    i, oldpos, oldq, newpos, newq, Ng, rng = select_and_propose(
        n, guest_offsets, occupancy, rng_seed, rng_counter, movetype, step_trans, step_rot, batch.cells[batch.framework_of[n]],
        refpoints, orientations, length(refpoints)
    )
    e_new = zero(T); rest = zero(T)
    for blk in Int32(1):nblocks_per_chain
        e_new += partial1[blk, n]
        rest += partial2[blk, n]
    end
    ΔU = (e_new - host_energy[i]) + rest

    u, rng = rand_uniform(rng, T)
    accept = metropolis_accept(ΔU, kT, u) & !iszero(Ng)
    if accept
        refpoints[i] = newpos
        orientations[i] = newq
        host_energy[i] = e_new
        energy[n] += ΔU
        energy_abs_accum[n] += abs(ΔU)
    end
    delta = onehot_movetype(movetype)
    attempted[n] = attempted[n] + delta
    accept && (accepted[n] = accepted[n] + delta)
    rng_counter[n] = rng_counter[n] + one(eltype(rng_counter))

    accept_flag[n] = UInt8(accept)
    move_species[n] = slot_species[i]
    move_oldpos[n] = oldpos; move_oldq[n] = oldq
    move_newpos[n] = newpos; move_newq[n] = newq
end

# Structure-factor change of an accepted pose change of one molecule of species `move_species[n]`.
@kernel function apply_sk_mix_kernel!(
        Sk, sk_abs_accum, batch, @Const(accept_flag), @Const(move_species), @Const(move_oldpos), @Const(move_oldq),
        @Const(move_newpos), @Const(move_newq), guests::Guests{T, N, S}, @Const(k_offsets)
    ) where {T, N, S}
    idx = @index(Global, NTuple)
    lane, n = idx[1], idx[2]
    L = @ndrange()[1]
    if !iszero(accept_flag[n])
        tpl = species_template(guests, move_species[n])
        old_sites = guest_sites_at(tpl, move_oldpos[n], move_oldq[n])
        new_sites = guest_sites_at(tpl, move_newpos[n], move_newq[n])
        ds_bound = 2 * sum(abs, tpl.charges)
        fw = batch.framework_of[n]
        kr_lo = k_offsets[n] + one(eltype(k_offsets)); kr_hi = k_offsets[n + 1]
        kr_lo_b = batch.k_offsets[fw] + one(eltype(batch.k_offsets)); kr_hi_b = batch.k_offsets[fw + 1]
        for rel in lane:L:(kr_hi - kr_lo + one(kr_hi))
            kk = kr_lo + rel - one(rel)
            kk_b = kr_lo_b + rel - one(rel)
            ds, _ = _reciprocal_move_delta_k(batch.ks[kk_b], tpl.charges, old_sites, new_sites, Sk[kk])
            Sk[kk] += ds
            sk_abs_accum[kk] += ds_bound
        end
    end
end

function check_launch(who, groupsize, nblocks_per_chain, ws::MoveWorkspace)
    ispow2(groupsize) || throw(ArgumentError("$who: groupsize=$groupsize must be a power of two"))
    nblocks_per_chain >= 1 || throw(ArgumentError("$who: nblocks_per_chain=$nblocks_per_chain must be >= 1"))
    nblocks_per_chain <= ws.nblocks_max ||
        throw(ArgumentError("$who: nblocks_per_chain=$nblocks_per_chain exceeds the workspace's nblocks_max=$(ws.nblocks_max)"))
    return nothing
end

function check_state(who, state, guests::Guests{T, N, S}, batch) where {T, N, S}
    (state.nspecies == S && batch.nspecies == S) ||
        throw(ArgumentError("$who: guests has $S species, state $(state.nspecies), batch $(batch.nspecies)"))
    return nothing
end

"""
    mc_step!(ws::MixtureWorkspace, batch, state, guests::Guests, movetype, step_trans, step_rot, kT;
             backend = CPU(), groupsize = DEFAULT_GROUPSIZE,
             nblocks_per_chain = default_nblocks_per_chain(T, state.nsys)) -> nothing

`mc_step!` for a mixture state: the molecule that moves is uniform over the chain's live molecules
of every species, and its own species' sites, types and charges enter the energy. `guests` must be
`compact_guests(batch, guests)` for the host-resident batch.
"""
function mc_step!(
        ws::MixtureWorkspace, batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T, N, S},
        movetype::Integer, step_trans, step_rot, kT::T;
        backend = CPU(), groupsize::Integer = DEFAULT_GROUPSIZE, nblocks_per_chain::Integer = default_nblocks_per_chain(T, state.nsys)
    ) where {T, N, S}
    movetype in (MOVE_TRANSLATION, MOVE_ROTATION, MOVE_REINSERTION) || throw(
        ArgumentError("mc_step!: movetype=$movetype must be MOVE_TRANSLATION, MOVE_ROTATION or MOVE_REINSERTION")
    )
    check_launch("mc_step!", groupsize, nblocks_per_chain, ws.base)
    check_state("mc_step!", state, guests, batch)
    G = Int(groupsize)
    nbpc = Int32(nblocks_per_chain)
    mt = Int32(movetype)
    nsys = state.nsys
    w = ws.base

    evaluate_move_mix_kernel!(backend)(
        w.partial1, w.partial2, state.refpoints, state.orientations, state.Sk, state.slot_species, batch, guests,
        state.guest_offsets, state.occupancy, state.k_offsets, state.rng_seed, state.rng_counter, mt, step_trans,
        step_rot, nbpc, Val(G);
        ndrange = (G, nblocks_per_chain, nsys), workgroupsize = (G, 1, 1)
    )
    KernelAbstractions.synchronize(backend)

    decide_move_mix_kernel!(backend)(
        state.refpoints, state.orientations, state.host_energy, state.energy, state.energy_abs_accum,
        state.rng_counter, state.accepted, state.attempted, w.accept_flag, ws.move_species, w.move_oldpos, w.move_oldq,
        w.move_newpos, w.move_newq, w.partial1, w.partial2, batch, state.slot_species, state.guest_offsets,
        state.occupancy, state.rng_seed, mt, step_trans, step_rot, kT, nbpc;
        ndrange = nsys
    )
    KernelAbstractions.synchronize(backend)

    apply_sk_mix_kernel!(backend)(
        state.Sk, state.sk_abs_accum, batch, w.accept_flag, ws.move_species, w.move_oldpos, w.move_oldq, w.move_newpos,
        w.move_newq, guests, state.k_offsets;
        ndrange = (nblocks_per_chain * G, nsys)
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Exchange moves

# Per-system pose-independent energy of inserting species `s` into a system holding `counts[t]`
# molecules of each species `t`: `p[s, n] + sum_t q[s, t, n] counts[t]`. `mixture_constant_energy`
# is quadratic plus linear in the counts, so these differences are exactly affine.
"""
    exchange_constant_coeffs(ff, batch, guests::Guests) -> (p, q)

Coefficients of the pose-independent part of an insertion of species `s` into system `n` holding
`counts` molecules: `p[s, n] + sum_t q[s, t, n] * counts[t]`, `p` of size `S x nsys` and `q` of
size `S x S x nsys`. `batch` must be host-resident.
"""
function exchange_constant_coeffs(ff::ForceField{T}, batch::FrameworkBatch{T}, guests::Guests{T, N, S}) where {T, N, S}
    nsys = batch.nsys
    p = Matrix{T}(undef, S, nsys)
    q = Array{T, 3}(undef, S, S, nsys)
    unit(s) = [Int(i == s) for i in 1:S]
    for n in 1:nsys
        E(c) = mixture_constant_energy(ff, batch, guests, n, c)
        E0 = E(zeros(Int, S))
        for s in 1:S
            p[s, n] = E(unit(s)) - E0
            for t in 1:S
                q[s, t, n] = (E(unit(t) .+ unit(s)) - E(unit(t))) - p[s, n]
            end
        end
    end
    return p, q
end

@inline function exchange_constant_mix(const_p, const_q, counts, s, n, ::Val{S}, remove::Bool) where {S}
    acc = const_p[s, n]
    for t in 1:S
        c = counts[t, n] - (remove & (t == s))
        acc += const_q[s, t, n] * c
    end
    return acc
end

@inline function select_insert_species(n, rng_seed, rng_counter, ::Val{S}) where {S}
    rng = ChainRNG(rng_seed[n], rng_counter[n], zero(Int32))
    s, rng = rand_range(rng, Int32(S))
    return s, rng
end

# Chain `n`'s deletion draw: species uniformly, then the `r`-th live molecule of that species, `r`
# uniform in `1:counts[s, n]`. A species without molecules selects slot `guest_offsets[n] + 1` (or
# the clamped index when the system has no capacity), whose outcome the decide kernel never commits.
@inline function select_delete_mix(n, guest_offsets, occupancy, slot_species, counts, rng_seed, rng_counter, nrefpoints, ::Val{S}) where {S}
    rng = ChainRNG(rng_seed[n], rng_counter[n], zero(Int32))
    s, rng = rand_range(rng, Int32(S))
    Ns = counts[s, n]
    r, rng = rand_range(rng, max(Ns, one(Ns)))
    gr0 = guest_offsets[n]
    i = gr0 + one(gr0)
    seen = zero(Ns)
    for j in (gr0 + one(gr0)):(gr0 + occupancy[n])
        if slot_species[j] == s
            seen += one(Ns)
            if seen == r
                i = j
                break
            end
        end
    end
    return clamp(i, one(gr0), Int32(nrefpoints)), s, Ns, rng
end

@kernel function evaluate_insert_mix_kernel!(
        partial1, partial2, @Const(refpoints), @Const(orientations), @Const(Sk), @Const(slot_species), batch,
        guests::Guests{T, N, S}, @Const(guest_offsets), @Const(occupancy), @Const(k_offsets), @Const(rng_seed),
        @Const(rng_counter), nblocks_per_chain::Int32, ::Val{G}
    ) where {T, N, S, G}
    tid = @index(Local, Linear)
    grp = @index(Group, NTuple)
    b, n = grp[2], grp[3]
    @uniform nsteps = trailing_zeros(G)

    fw = batch.framework_of[n]
    A = batch.cells[fw]; invA = batch.invcells[fw]; alpha = batch.alphas[fw]
    s, rng = select_insert_species(n, rng_seed, rng_counter, Val(S))
    tpl = guests.templates[s]
    pos, q, rng = propose_reinsertion(rng, A)

    L = nblocks_per_chain * G
    lane = (b - one(Int32)) * G + tid
    gr0 = guest_offsets[n]
    Ng = occupancy[n]
    a0 = batch.atom_offsets[fw]
    natoms = batch.atom_offsets[fw + 1] - a0
    host_new_partial = host_guest_realspace_energy_range(
        pos, q, tpl, batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff,
        batch.positions, batch.types, batch.charges, (a0 + lane):L:(a0 + natoms), A, invA, alpha
    )
    gr_lo = gr0 + one(gr0); gr_hi = gr0 + Ng
    E_lj_partial, E_sr_partial = guest_pair_realspace_energy_range_mix(
        guests, slot_species, tpl, pos, q, refpoints, orientations, (gr_lo + lane - 1):L:gr_hi, zero(gr0),
        batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff, A, invA, alpha
    )
    kr_lo = k_offsets[n] + one(eltype(k_offsets)); kr_hi = k_offsets[n + 1]
    kr_lo_b = batch.k_offsets[fw] + one(eltype(batch.k_offsets)); kr_hi_b = batch.k_offsets[fw + 1]
    zero_sites = no_guest_sites(T, Val(N))
    test_sites = guest_sites_at(tpl, pos, q)
    ΔU_recip_partial = reciprocal_exchange_energy(
        tpl, zero_sites, test_sites, view(batch.ks, (kr_lo_b + lane - 1):L:kr_hi_b),
        view(batch.kprefactor, (kr_lo_b + lane - 1):L:kr_hi_b), view(Sk, (kr_lo + lane - 1):L:kr_hi)
    )

    buf1 = @localmem T (G,)
    buf2 = @localmem T (G,)
    buf1[tid] = host_new_partial
    buf2[tid] = E_lj_partial + T(KE) * E_sr_partial + ΔU_recip_partial
    @synchronize()
    for step in 1:nsteps
        stride = G >> step
        if tid <= stride
            buf1[tid] += buf1[tid + stride]
            buf2[tid] += buf2[tid + stride]
        end
        @synchronize()
    end
    grp2 = @index(Group, NTuple)
    b2, n2 = grp2[2], grp2[3]
    tid == 1 && (partial1[b2, n2] = buf1[1]; partial2[b2, n2] = buf2[1])
end

@kernel function decide_insert_mix_kernel!(
        refpoints, orientations, host_energy, slot_species, counts, occupancy, energy, energy_abs_accum, rng_counter,
        capacity_hits, accept_flag, move_species, move_newpos, move_newq, @Const(partial1), @Const(partial2), batch,
        ::Val{S}, @Const(guest_offsets), @Const(rng_seed), @Const(fugacity), kT::T, @Const(const_p), @Const(const_q),
        nblocks_per_chain::Int32
    ) where {T, S}
    n = @index(Global, Linear)
    fw = batch.framework_of[n]
    A = batch.cells[fw]
    V = batch.volumes[fw]
    gr0 = guest_offsets[n]
    Ng = occupancy[n]
    cap = guest_offsets[n + 1] - gr0

    s, rng = select_insert_species(n, rng_seed, rng_counter, Val(S))
    pos, q, rng = propose_reinsertion(rng, A)
    u, rng = rand_uniform(rng, T)

    e_new = zero(T); rest = zero(T)
    for blk in Int32(1):nblocks_per_chain
        e_new += partial1[blk, n]
        rest += partial2[blk, n]
    end
    ΔU = e_new + rest + exchange_constant_mix(const_p, const_q, counts, s, n, Val(S), false)

    log_pref = log_insertion_prefactor(fugacity[s, n], V, kT, counts[s, n])
    would_accept = metropolis_accept_muvt(ΔU, kT, log_pref, u)
    at_capacity = !(Ng < cap)
    accept = would_accept & !at_capacity
    capacity_hits[n] = UInt8(would_accept & at_capacity)

    if accept
        slot = gr0 + Ng + one(gr0)
        refpoints[slot] = pos
        orientations[slot] = q
        host_energy[slot] = e_new
        slot_species[slot] = Int8(s)
        counts[s, n] += one(eltype(counts))
        occupancy[n] = Ng + one(Ng)
        energy[n] += ΔU
        energy_abs_accum[n] += abs(ΔU)
    end
    accept_flag[n] = UInt8(accept)
    move_species[n] = Int8(s)
    move_newpos[n] = pos; move_newq[n] = q
    rng_counter[n] = rng_counter[n] + one(eltype(rng_counter))
end

@kernel function evaluate_delete_mix_kernel!(
        partial1, partial2, @Const(refpoints), @Const(orientations), @Const(Sk), @Const(slot_species), @Const(counts), batch,
        guests::Guests{T, N, S}, @Const(guest_offsets), @Const(occupancy), @Const(k_offsets), @Const(rng_seed),
        @Const(rng_counter), nblocks_per_chain::Int32, ::Val{G}
    ) where {T, N, S, G}
    tid = @index(Local, Linear)
    grp = @index(Group, NTuple)
    b, n = grp[2], grp[3]
    @uniform nsteps = trailing_zeros(G)

    fw = batch.framework_of[n]
    i, s, _, _ = select_delete_mix(
        n, guest_offsets, occupancy, slot_species, counts, rng_seed, rng_counter, length(refpoints), Val(S)
    )
    tpl = guests.templates[s]
    pos = refpoints[i]; q = orientations[i]

    L = nblocks_per_chain * G
    lane = (b - one(Int32)) * G + tid
    A = batch.cells[fw]; invA = batch.invcells[fw]; alpha = batch.alphas[fw]
    gr0 = guest_offsets[n]
    gr_lo = gr0 + one(gr0); gr_hi = gr0 + occupancy[n]
    E_lj_partial, E_sr_partial = guest_pair_realspace_energy_range_mix(
        guests, slot_species, tpl, pos, q, refpoints, orientations, (gr_lo + lane - 1):L:gr_hi, i,
        batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff, A, invA, alpha
    )
    kr_lo = k_offsets[n] + one(eltype(k_offsets)); kr_hi = k_offsets[n + 1]
    kr_lo_b = batch.k_offsets[fw] + one(eltype(batch.k_offsets)); kr_hi_b = batch.k_offsets[fw + 1]
    zero_sites = no_guest_sites(T, Val(N))
    sites_i = guest_sites_at(tpl, pos, q)
    ΔU_recip_partial = reciprocal_exchange_energy(
        tpl, sites_i, zero_sites, view(batch.ks, (kr_lo_b + lane - 1):L:kr_hi_b),
        view(batch.kprefactor, (kr_lo_b + lane - 1):L:kr_hi_b), view(Sk, (kr_lo + lane - 1):L:kr_hi)
    )

    buf1 = @localmem T (G,)
    buf2 = @localmem T (G,)
    buf1[tid] = E_lj_partial + T(KE) * E_sr_partial
    buf2[tid] = ΔU_recip_partial
    @synchronize()
    for step in 1:nsteps
        stride = G >> step
        if tid <= stride
            buf1[tid] += buf1[tid + stride]
            buf2[tid] += buf2[tid + stride]
        end
        @synchronize()
    end
    grp2 = @index(Group, NTuple)
    b2, n2 = grp2[2], grp2[3]
    tid == 1 && (partial1[b2, n2] = buf1[1]; partial2[b2, n2] = buf2[1])
end

@kernel function decide_delete_mix_kernel!(
        refpoints, orientations, host_energy, slot_species, counts, occupancy, energy, energy_abs_accum, rng_counter,
        accept_flag, move_species, move_newpos, move_newq, @Const(partial1), @Const(partial2), batch, ::Val{S},
        @Const(guest_offsets), @Const(rng_seed), @Const(fugacity), kT::T, @Const(const_p), @Const(const_q),
        nblocks_per_chain::Int32
    ) where {T, S}
    n = @index(Global, Linear)
    V = batch.volumes[batch.framework_of[n]]
    Ng = occupancy[n]
    i, s, Ns, rng = select_delete_mix(
        n, guest_offsets, occupancy, slot_species, counts, rng_seed, rng_counter, length(refpoints), Val(S)
    )
    u, rng = rand_uniform(rng, T)

    gg_term = zero(T); recip_term = zero(T)
    for blk in Int32(1):nblocks_per_chain
        gg_term += partial1[blk, n]
        recip_term += partial2[blk, n]
    end
    const_term_n1 = exchange_constant_mix(const_p, const_q, counts, s, n, Val(S), true)
    ΔU = -(host_energy[i] + gg_term + const_term_n1) + recip_term

    log_pref = log_deletion_prefactor(fugacity[s, n], V, kT, max(Ns, one(Ns)))
    accept = metropolis_accept_muvt(ΔU, kT, log_pref, u) & !iszero(Ns)

    gr0 = guest_offsets[n]
    pos = refpoints[i]; q = orientations[i]
    if accept
        hi = gr0 + Ng
        if i != hi
            refpoints[i] = refpoints[hi]
            orientations[i] = orientations[hi]
            host_energy[i] = host_energy[hi]
            slot_species[i] = slot_species[hi]
        end
        slot_species[hi] = zero(eltype(slot_species))
        counts[s, n] -= one(eltype(counts))
        occupancy[n] = Ng - one(Ng)
        energy[n] += ΔU
        energy_abs_accum[n] += abs(ΔU)
    end
    accept_flag[n] = UInt8(accept)
    move_species[n] = Int8(s)
    move_newpos[n] = pos; move_newq[n] = q
    rng_counter[n] = rng_counter[n] + one(eltype(rng_counter))
end

@kernel function apply_exchange_sk_mix_kernel!(
        Sk, sk_abs_accum, batch, @Const(accept_flag), @Const(move_species), @Const(pose_pos), @Const(pose_q),
        guests::Guests{T, N, S}, @Const(k_offsets), ::Val{INSERT}
    ) where {T, N, S, INSERT}
    idx = @index(Global, NTuple)
    lane, n = idx[1], idx[2]
    L = @ndrange()[1]
    if !iszero(accept_flag[n])
        tpl = species_template(guests, move_species[n])
        sites = guest_sites_at(tpl, pose_pos[n], pose_q[n])
        zero_sites = no_guest_sites(T, Val(N))
        old_sites = INSERT ? zero_sites : sites
        new_sites = INSERT ? sites : zero_sites
        ds_bound = 2 * sum(abs, tpl.charges)
        fw = batch.framework_of[n]
        kr_lo = k_offsets[n] + one(eltype(k_offsets)); kr_hi = k_offsets[n + 1]
        kr_lo_b = batch.k_offsets[fw] + one(eltype(batch.k_offsets)); kr_hi_b = batch.k_offsets[fw + 1]
        for rel in lane:L:(kr_hi - kr_lo + one(kr_hi))
            kk = kr_lo + rel - one(rel)
            kk_b = kr_lo_b + rel - one(rel)
            ds, _ = _reciprocal_move_delta_k(batch.ks[kk_b], tpl.charges, old_sites, new_sites, Sk[kk])
            Sk[kk] += ds
            sk_abs_accum[kk] += ds_bound
        end
    end
end

# `fugacity` (S x nsys, Pa) to the eV/Å^3 convention the prefactors use, on `backend`.
device_fugacity(backend, ::Type{T}, fugacity, S, nsys) where {T} = begin
    size(fugacity) == (S, nsys) || throw(DimensionMismatch("fugacity must be $S x $nsys (species x systems), got $(size(fugacity))"))
    adapt(backend, T(PASCAL) .* T.(fugacity))
end

"""
    mc_insert!(ws::MixtureWorkspace, batch, state, guests::Guests, const_p, const_q, fugacity, kT; ...)
    mc_delete!(ws::MixtureWorkspace, batch, state, guests::Guests, const_p, const_q, fugacity, kT; ...)
    mc_exchange!(rng, ws::MixtureWorkspace, batch, state, guests::Guests, const_p, const_q, fugacity, kT; ...)

The single-species exchange moves for a mixture. `fugacity[s, n]` is species `s`'s fugacity in
system `n` in pascals (`peng_robinson_fugacity` for a mixture, `y_s f` included);
`const_p`/`const_q` come from `exchange_constant_coeffs(ff, host_batch, guests)`. Each attempt
draws its species (and, for a deletion, the molecule) from the chain's own RNG stream; a deletion
of a species with no molecule is rejected and still advances the counter. As for one species,
`mc_insert!`/`mc_delete!` alone do not satisfy detailed balance: use `mc_exchange!`, which flips
one fair coin per launch.
"""
function mc_insert!(
        ws::MixtureWorkspace, batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T, N, S},
        const_p, const_q, fugacity, kT::T;
        backend = CPU(), groupsize::Integer = DEFAULT_GROUPSIZE, nblocks_per_chain::Integer = default_nblocks_per_chain(T, state.nsys)
    ) where {T, N, S}
    check_launch("mc_insert!", groupsize, nblocks_per_chain, ws.base)
    check_state("mc_insert!", state, guests, batch)
    G = Int(groupsize)
    nbpc = Int32(nblocks_per_chain)
    nsys = state.nsys
    w = ws.base
    dfug = device_fugacity(backend, T, fugacity, S, nsys)

    evaluate_insert_mix_kernel!(backend)(
        w.partial1, w.partial2, state.refpoints, state.orientations, state.Sk, state.slot_species, batch, guests,
        state.guest_offsets, state.occupancy, state.k_offsets, state.rng_seed, state.rng_counter, nbpc, Val(G);
        ndrange = (G, nblocks_per_chain, nsys), workgroupsize = (G, 1, 1)
    )
    KernelAbstractions.synchronize(backend)

    decide_insert_mix_kernel!(backend)(
        state.refpoints, state.orientations, state.host_energy, state.slot_species, state.counts, state.occupancy,
        state.energy, state.energy_abs_accum, state.rng_counter, w.capacity_hits, w.accept_flag, ws.move_species,
        w.move_newpos, w.move_newq, w.partial1, w.partial2, batch, Val(S), state.guest_offsets, state.rng_seed, dfug,
        kT, const_p, const_q, nbpc; ndrange = nsys
    )
    KernelAbstractions.synchronize(backend)

    apply_exchange_sk_mix_kernel!(backend)(
        state.Sk, state.sk_abs_accum, batch, w.accept_flag, ws.move_species, w.move_newpos, w.move_newq, guests,
        state.k_offsets, Val(true); ndrange = (nblocks_per_chain * G, nsys)
    )
    KernelAbstractions.synchronize(backend)

    hits = Array(w.capacity_hits)
    any(!iszero, hits) && throw(
        ArgumentError(
            "mc_insert!: system(s) $(findall(!iszero, hits)) hit capacity on a move the Metropolis " *
                "test would otherwise have accepted; the chain would sample a truncated distribution " *
                "-- raise capacity, lower fugacity/pressure, or attempt fewer insertions per cycle"
        )
    )
    return nothing
end

function mc_delete!(
        ws::MixtureWorkspace, batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T, N, S},
        const_p, const_q, fugacity, kT::T;
        backend = CPU(), groupsize::Integer = DEFAULT_GROUPSIZE, nblocks_per_chain::Integer = default_nblocks_per_chain(T, state.nsys)
    ) where {T, N, S}
    check_launch("mc_delete!", groupsize, nblocks_per_chain, ws.base)
    check_state("mc_delete!", state, guests, batch)
    G = Int(groupsize)
    nbpc = Int32(nblocks_per_chain)
    nsys = state.nsys
    w = ws.base
    dfug = device_fugacity(backend, T, fugacity, S, nsys)

    evaluate_delete_mix_kernel!(backend)(
        w.partial1, w.partial2, state.refpoints, state.orientations, state.Sk, state.slot_species, state.counts, batch,
        guests, state.guest_offsets, state.occupancy, state.k_offsets, state.rng_seed, state.rng_counter, nbpc, Val(G);
        ndrange = (G, nblocks_per_chain, nsys), workgroupsize = (G, 1, 1)
    )
    KernelAbstractions.synchronize(backend)

    decide_delete_mix_kernel!(backend)(
        state.refpoints, state.orientations, state.host_energy, state.slot_species, state.counts, state.occupancy,
        state.energy, state.energy_abs_accum, state.rng_counter, w.accept_flag, ws.move_species, w.move_newpos,
        w.move_newq, w.partial1, w.partial2, batch, Val(S), state.guest_offsets, state.rng_seed, dfug, kT,
        const_p, const_q, nbpc; ndrange = nsys
    )
    KernelAbstractions.synchronize(backend)

    apply_exchange_sk_mix_kernel!(backend)(
        state.Sk, state.sk_abs_accum, batch, w.accept_flag, ws.move_species, w.move_newpos, w.move_newq, guests,
        state.k_offsets, Val(false); ndrange = (nblocks_per_chain * G, nsys)
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

function mc_exchange!(
        rng::AbstractRNG, ws::MixtureWorkspace, batch::FrameworkBatch{T}, state::SystemState{T}, guests::Guests{T},
        const_p, const_q, fugacity, kT::T;
        backend = CPU(), groupsize::Integer = DEFAULT_GROUPSIZE, nblocks_per_chain::Integer = default_nblocks_per_chain(T, state.nsys)
    ) where {T}
    do_insert = rand(rng, Bool)
    if do_insert
        mc_insert!(ws, batch, state, guests, const_p, const_q, fugacity, kT; backend, groupsize, nblocks_per_chain)
    else
        mc_delete!(ws, batch, state, guests, const_p, const_q, fugacity, kT; backend, groupsize, nblocks_per_chain)
    end
    return do_insert
end

# ---------------------------------------------------------------------------------------------
# Energy audit

"""
    audit_energy!(batch, state, guests::Guests, ff, n, nmoves; tol = nothing, sk_tol = nothing) -> nothing

`audit_energy!` for a mixture, fail-fast at every stage. Before the structure-factor and energy
checks of the single-species audit, with each slot's own species template, it verifies the species
bookkeeping: `counts[:, n]` equals the species histogram of `slot_species` over the live slots,
sums to `occupancy[n]`, every live slot holds a species in `1:S`, every slot beyond the live range
holds `0`, and padding sites carry zero charge and the padding type. The energy tolerance scales
with the sum of the magnitudes of the terms `total_energy` adds (host-guest, guest-guest and
reciprocal), computed from the configuration itself.
"""
function audit_energy!(
        batch::FrameworkBatch{F}, state::SystemState{F}, guests::Guests{F, N, S}, ff::ForceField{F}, n::Integer, nmoves::Integer;
        tol::Union{Nothing, F} = nothing, sk_tol::Union{Nothing, F} = nothing
    ) where {F, N, S}
    check_state("audit_energy!", state, guests, batch)
    occ = nguests(state, n)
    cap = capacity(state, n)
    occ <= cap ||
        throw(ArgumentError("energy audit failed for system $n ($F): occupancy $occ exceeds capacity $cap"))
    gr = guest_range(state, n)
    sp = state.slot_species
    for j in gr
        1 <= sp[j] <= S || throw(
            ArgumentError("energy audit failed for system $n ($F): live slot $j holds species $(sp[j]), not in 1:$S")
        )
    end
    for j in (last(gr) + 1):(state.guest_offsets[n + 1])
        iszero(sp[j]) || throw(
            ArgumentError("energy audit failed for system $n ($F): unoccupied slot $j holds species $(sp[j])")
        )
    end
    hist = [count(==(s), view(sp, gr)) for s in 1:S]
    hist == state.counts[:, n] || throw(
        ArgumentError("energy audit failed for system $n ($F): counts $(state.counts[:, n]) disagree with the slot species histogram $hist")
    )
    sum(hist) == occ || throw(
        ArgumentError("energy audit failed for system $n ($F): species counts sum to $(sum(hist)), occupancy is $occ")
    )
    cg = compact_guests(batch, guests)
    padtype = size(batch.sigma, 1)
    for s in 1:S
        m = guests.nsites[s]
        t = cg.templates[s]
        (all(iszero, t.charges[(m + 1):N]) && all(==(padtype), t.types[(m + 1):N])) || throw(
            ArgumentError("energy audit failed ($F): species $s's padding sites carry charge or a real LJ type")
        )
    end

    kr = kvec_range(state, n)
    krb = batch_kvec_range(batch, n)
    sitepos, siteq = guest_site_positions_charges_mix(cg, sp, state.refpoints, state.orientations, gr)
    rebuilt_Sk = view(batch.Shost, krb) .+ structure_factor(view(batch.ks, krb), sitepos, siteq)
    nterms_rebuild = length(gr) * N
    total_abs_charge = sum(abs, siteq)
    for offset in eachindex(kr, krb)
        kidx = kr[offset]
        running = state.Sk[kidx]
        rebuilt = rebuilt_Sk[offset]
        rebuild_magnitude = nterms_rebuild * (abs(batch.Shost[krb[offset]]) + total_abs_charge)
        τk = something(sk_tol, sk_audit_tolerance(state.sk_abs_accum[kidx], rebuild_magnitude, nmoves))
        discrepancy = abs(rebuilt - running)
        discrepancy <= τk || throw(
            ArgumentError(
                "energy audit failed for system $n ($F): structure factor at k-vector $offset disagrees with the " *
                    "poses: running=$running, rebuilt=$rebuilt, discrepancy=$discrepancy exceeds tolerance $τk " *
                    "over $nmoves accepted move(s) since the last audit"
            )
        )
    end
    state.Sk[kr] .= rebuilt_Sk
    state.sk_abs_accum[kr] .= zero(F)

    recomputed, scale = total_energy_and_scale(batch, state, guests, ff, n)
    accumulated = state.energy[n]
    recompute_magnitude = max(abs(accumulated), abs(recomputed), scale)
    τ = something(tol, energy_audit_tolerance(state.energy_abs_accum[n], recompute_magnitude, nmoves))
    discrepancy = abs(recomputed - accumulated)
    discrepancy <= τ || throw(
        ArgumentError(
            "energy audit failed for system $n ($F): accumulated=$accumulated, recomputed=$recomputed, " *
                "discrepancy=$discrepancy exceeds tolerance $τ over $nmoves accepted move(s) since the last audit"
        )
    )
    state.energy[n] = recomputed
    state.energy_abs_accum[n] = zero(F)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# GCMC driver

"""
    MixtureGCMCResult{F}

Per-system result of a mixture GCMC run: `loading[s]`/`loading_err[s]` are species `s`'s
production-average molecule count and its cycle-block standard error, `energy`/`energy_err` the
total configuration energy (eV), `max_occupancy`/`capacity` the highest total occupancy reached
against the shared capacity, and `ncycles` the number of production cycles.
"""
struct MixtureGCMCResult{F}
    loading::Vector{F}
    loading_err::Vector{F}
    energy::F
    energy_err::F
    max_occupancy::Int
    capacity::Int
    ncycles::Int
end

"""
    run_gcmc!(batch, state, guests::Guests, ff; T, n_warmup, n_production, n_audit, step_trans,
              step_rot, fugacity, exchange_prob = 0.5, cycle_length = 20, seed = 0, nblocks = 10,
              backend = CPU(), groupsize, nblocks_per_chain) -> Vector{MixtureGCMCResult}

`run_gcmc!` for a mixture: the single-species cycle structure (a cycle is exactly `cycle_length`
attempts, independent of the occupancy, each an exchange with probability `exchange_prob` and an NVT move
otherwise) with `fugacity[s, n]` (Pa, `S x nsys`) per species and system, and a per-species loading.
The heat of adsorption is not reported.
"""
function run_gcmc!(
        batch::FrameworkBatch{F}, state::SystemState{F}, guests::Guests{F, N, S}, ff::ForceField{F};
        T, n_warmup::Integer, n_production::Integer, n_audit::Integer, step_trans, step_rot, fugacity,
        exchange_prob::Real = 0.5, cycle_length::Integer = 20, seed::Integer = 0, nblocks::Integer = 10,
        backend = CPU(), groupsize::Integer = DEFAULT_GROUPSIZE, nblocks_per_chain::Integer = default_nblocks_per_chain(F, state.nsys)
    ) where {F, N, S}
    check_state("run_gcmc!", state, guests, batch)
    n_warmup >= 0 || throw(ArgumentError("n_warmup=$n_warmup must be >= 0"))
    cycle_length >= 1 || throw(ArgumentError("cycle_length=$cycle_length must be >= 1"))
    n_production >= 1 || throw(ArgumentError("n_production=$n_production must be >= 1"))
    n_audit >= 1 || throw(ArgumentError("n_audit=$n_audit must be >= 1"))
    0 <= exchange_prob <= 1 || throw(ArgumentError("exchange_prob=$exchange_prob must be in [0, 1]"))
    nsys = state.nsys
    size(fugacity) == (S, nsys) || throw(DimensionMismatch("fugacity must be $S x $nsys (species x systems), got $(size(fugacity))"))
    kT = F(KB * ustrip_maybe(u"K", T))
    fug = F[ustrip_maybe(u"Pa", f) for f in fugacity]
    any_guests = !isempty(state.refpoints)

    cg = compact_guests(batch, guests)
    p_host, q_host = exchange_constant_coeffs(ff, batch, guests)
    db = adapt(backend, batch)
    dst = adapt(backend, state)
    dstep_trans = adapt(backend, F.(step_trans))
    dstep_rot = adapt(backend, F.(step_rot))
    dp = adapt(backend, p_host); dq = adapt(backend, q_host)
    ws = MixtureWorkspace(F, nsys, nblocks_per_chain; backend)

    rng_move = Xoshiro(seed)
    movechoices = (MOVE_TRANSLATION, MOVE_ROTATION, MOVE_REINSERTION)

    occ_host = Vector{Int32}(undef, nsys)
    occ_prev = Vector{Int32}(undef, nsys)
    copyto!(occ_prev, dst.occupancy)
    counts_host = Matrix{Int32}(undef, S, nsys)
    energy_host = Vector{F}(undef, nsys)
    energy_samples = Matrix{F}(undef, nsys, n_production)
    loading_samples = Array{F, 3}(undef, S, nsys, n_production)
    max_occupancy = zeros(Int, nsys)

    # Bookkeeping of accepted moves since the last audit, as in the single-species driver: the
    # audit tolerance scales with the number of accepted moves, NVT and exchange.
    exchange_accepted = zeros(Int, nsys)
    nvt_accepted_offset = zeros(Int, nsys)
    last_accepted = zeros(Int, nsys)
    last_exchange_accepted = zeros(Int, nsys)
    cycles_since_audit = Ref(0)

    function run_audit!()
        copyto!(state.refpoints, dst.refpoints)
        copyto!(state.orientations, dst.orientations)
        copyto!(state.occupancy, dst.occupancy)
        copyto!(state.slot_species, dst.slot_species)
        copyto!(state.counts, dst.counts)
        copyto!(state.Sk, dst.Sk)
        copyto!(state.sk_abs_accum, dst.sk_abs_accum)
        copyto!(state.energy, dst.energy)
        copyto!(state.energy_abs_accum, dst.energy_abs_accum)
        copyto!(state.host_energy, dst.host_energy)
        copyto!(state.accepted, dst.accepted)
        for n in 1:nsys
            total = nvt_accepted_offset[n] + Int(sum(state.accepted[n])) + exchange_accepted[n]
            prev = last_accepted[n] + last_exchange_accepted[n]
            nmoves = max(total - prev, 1)
            audit_energy!(batch, state, guests, ff, n, nmoves)
            last_accepted[n] = nvt_accepted_offset[n] + Int(sum(state.accepted[n]))
            last_exchange_accepted[n] = exchange_accepted[n]
        end
        copyto!(dst.Sk, state.Sk)
        copyto!(dst.sk_abs_accum, state.sk_abs_accum)
        copyto!(dst.energy, state.energy)
        copyto!(dst.energy_abs_accum, state.energy_abs_accum)
        cycles_since_audit[] = 0
        return nothing
    end

    function run_cycle!()
        copyto!(occ_host, dst.occupancy)
        copyto!(occ_prev, occ_host)
        for n in eachindex(occ_host)
            max_occupancy[n] = max(max_occupancy[n], Int(occ_host[n]))
        end
        nsteps = Int(cycle_length)
        if any_guests
            for _ in 1:nsteps
                do_exchange = !iszero(exchange_prob) && rand(rng_move, F) < F(exchange_prob)
                if do_exchange
                    mc_exchange!(rng_move, ws, db, dst, cg, dp, dq, fug, kT; backend, groupsize, nblocks_per_chain)
                    copyto!(occ_host, dst.occupancy)
                    for n in eachindex(occ_host)
                        occ_host[n] == occ_prev[n] || (exchange_accepted[n] += 1)
                    end
                    copyto!(occ_prev, occ_host)
                else
                    movetype = rand(rng_move, movechoices)
                    mc_step!(ws, db, dst, cg, movetype, dstep_trans, dstep_rot, kT; backend, groupsize, nblocks_per_chain)
                end
            end
        end
        cycles_since_audit[] += 1
        cycles_since_audit[] >= n_audit && run_audit!()
        return nothing
    end

    for _ in 1:n_warmup
        run_cycle!()
    end
    copyto!(state.accepted, dst.accepted)
    for n in 1:nsys
        nvt_accepted_offset[n] += Int(sum(state.accepted[n]))
    end
    fill!(dst.accepted, zero(SVector{NMOVETYPES, Int32}))
    fill!(dst.attempted, zero(SVector{NMOVETYPES, Int32}))

    for c in 1:n_production
        run_cycle!()
        copyto!(energy_host, dst.energy)
        copyto!(occ_host, dst.occupancy)
        copyto!(counts_host, dst.counts)
        for n in 1:nsys
            energy_samples[n, c] = energy_host[n]
            for s in 1:S
                loading_samples[s, n, c] = F(counts_host[s, n])
            end
            max_occupancy[n] = max(max_occupancy[n], Int(occ_host[n]))
        end
    end

    for f in (:refpoints, :orientations, :occupancy, :slot_species, :counts, :Sk, :sk_abs_accum, :energy, :energy_abs_accum, :host_energy, :rng_counter, :accepted, :attempted)
        copyto!(getfield(state, f), getfield(dst, f))
    end

    results = Vector{MixtureGCMCResult{F}}(undef, nsys)
    for n in 1:nsys
        ℓ = Vector{F}(undef, S); ℓ_err = Vector{F}(undef, S)
        for s in 1:S
            ℓ[s], ℓ_err[s] = block_mean_sem(view(loading_samples, s, n, :), nblocks)
        end
        ē, ē_err = block_mean_sem(view(energy_samples, n, :), nblocks)
        results[n] = MixtureGCMCResult{F}(ℓ, ℓ_err, ē, ē_err, max_occupancy[n], Int(capacity(state, n)), n_production)
    end
    return results
end
