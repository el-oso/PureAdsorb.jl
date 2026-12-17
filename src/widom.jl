"""
    WidomResult

Per-system result of Widom test-particle insertion, with `W = exp(-ΔU/kT)` the Boltzmann
insertion weight:

- `mu_ex` (eV): excess chemical potential, `-kT·ln⟨W⟩`.
- `K_H` (Å³/eV): Henry's constant, `V⟨W⟩/kT`.
- `q_st` (eV): `kT - ⟨ΔU·W⟩/⟨W⟩`, kUPS's `heat_of_adsorption` (the negative of the isosteric
  heat of adsorption).
- `mu_ex_err`, `K_H_err`, `q_st_err`: standard errors of the above, from block statistics.
- `nsamples`: total insertions used; `nblocks`: number of blocks the standard errors are from.

Every field is `Float64` regardless of the `FrameworkBatch`'s own float type: `K_H` scales with
`exp(well depth/kT)`, so a strongly binding site can legitimately exceed Float32's range (a
Henry's constant too large to distinguish from certainty is a physically honest result, not an
error), and narrowing it to a smaller float type would silently turn that result into `Inf`.
"""
struct WidomResult
    mu_ex::Float64
    mu_ex_err::Float64
    K_H::Float64
    K_H_err::Float64
    q_st::Float64
    q_st_err::Float64
    nsamples::Int
    nblocks::Int
end

# System assigned to global insertion index `g` (position in `1:ninsert`, independent of chunk
# boundaries) under the run-length assignment: `run` consecutive values of `g` share a system
# before the assignment cycles to the next one, so device work-items adjacent in `g` read the
# same framework's tables.
sys_of_index(g::Integer, run::Integer, nsys::Integer) = Int32(mod1((g - 1) ÷ run + 1, nsys))

# `run` length `widom` uses when the caller does not override it: a quarter of one system's
# average share of the insertions, clamped so a small batch still gets `run >= 1` and a huge one
# does not let a single system dominate an entire chunk.
default_run(ninsert::Integer, nsys::Integer) = clamp((ninsert ÷ nsys) ÷ 4, 1, 256)

# Exact per-system insertion count under the run-length assignment: `run`-length runs cycle
# round-robin through systems `1:nsys`, and any insertions left over after the last full run are
# credited to the system holding that final, shorter run.
function system_counts(ninsert::Integer, nsys::Integer, run::Integer)
    q, rem = divrem(ninsert, run)
    full, hi = divrem(q, nsys)
    ns = fill(full * run, nsys)
    for r in 0:(hi - 1)
        ns[r + 1] += run
    end
    rem > 0 && (ns[mod(q, nsys) + 1] += rem)
    return ns
end

# Shoemake (1992) uniform random unit quaternion, in (x, y, z, w) order per the comment block
# above `rotate`: (√(1-u₁) cos 2πu₂, √u₁ sin 2πu₃, √u₁ cos 2πu₃, √(1-u₁) sin 2πu₂).
function shoemake_quaternion(rng::AbstractRNG, ::Type{T}) where {T}
    u1, u2, u3 = rand(rng), rand(rng), rand(rng)
    a, b = sqrt(1 - u1), sqrt(u1)
    return SVector{4, T}(a * cospi(2u2), b * sinpi(2u3), b * cospi(2u3), a * sinpi(2u2))
end

# Poses for global insertion indices `first_g:(first_g + length(sys_of) - 1)`.
function random_poses!(rng::AbstractRNG, sys_of, rpos, quat, first_g::Integer, run::Integer, nsys::Integer)
    for i in eachindex(sys_of, rpos, quat)
        sys_of[i] = sys_of_index(first_g + i - 1, run, nsys)
        rpos[i] = rand(rng, eltype(rpos))
        quat[i] = shoemake_quaternion(rng, eltype(eltype(quat)))
    end
    return nothing
end

# Boltzmann weight and its energy-weighted product, computed in Float64 regardless of `ΔU`'s own
# float type `F`: `exp(-ΔU/kT)` overflows in Float32 for a well only about 88.7 kT deep, well
# within the range `widom` must report accurately, so `widom` accumulates both quantities in
# Float64 and converts its final results to `F` only at the end. `ΔU·W` is forced to exactly zero
# whenever `W` itself underflows to exactly zero: a guest site within about 1e-3 Å of a host atom
# overflows the Lennard-Jones term to `Inf` (in `F`, hence also after conversion to Float64), and
# `Inf * 0.0` is `NaN`, not `0.0`.
function boltzmann_weight(ΔU::F, kT::F) where {F}
    ΔU64, kT64 = Float64(ΔU), Float64(kT)
    w = exp(-ΔU64 / kT64)
    return w, iszero(w) ? 0.0 : ΔU64 * w
end

# Phase 0 of the hard-core rejection stage (E3): one work-item per insertion, flagging (`0x01`)
# whether any guest site comes within `sqrt(rho2[...])` of a host atom of the matching compact
# type, using the SAME cell list `insertion_energy` used before E3 (now sized for this much
# shorter reach instead of the LJ/Ewald cutoff). `rho2` is flat, `nsys × N × ntypes`
# (`N = length(guest.sites)`), system `s`'s `(a, t)` entry at
# `(s-1)*N*ntypes + (a-1)*ntypes + t`; `reach0[s]` is that system's stencil half-width for this
# call's largest `rho2`.
#
# Each guest site scans the stencil around ITS OWN home cell, not a single stencil shared by the
# whole pose: a site's position can be far enough from the pose's reference point (a large
# `r_guest`) that an atom within `rho_at` of the site falls outside a stencil centered on the
# reference point's home cell instead. The site's fractional coordinate is wrapped into `[0,1)`
# (`wrap_frac`) before finding its home cell, since it can lie outside the stored cell entirely.
@kernel function hardcore_kernel!(flags, @Const(sys_of), @Const(rpos), @Const(quat), batch, guest, @Const(rho2), @Const(reach0), ntypes::Int32)
    i = @index(Global)
    s = sys_of[i]
    N = length(guest.sites)
    fw = batch.framework_of[s]
    a0 = batch.atom_offsets[fw]
    g0 = batch.cellgrid_offsets[fw] + 1
    g1 = batch.cellgrid_offsets[fw + 1]
    A = batch.cells[fw]
    invA = batch.invcells[fw]
    pos = A * rpos[i]
    gsites = map(sv -> rotate(quat[i], sv), guest.sites)
    cell_offsets = view(batch.cell_offsets, g0:g1)
    n = batch.ncells[fw]
    # `rho2`/`reach0` are `build_rejection_tables`' own per-call output, sized one slice per
    # SYSTEM (`s`), not per framework: rejection depends on `kT` too, so it is rebuilt fresh on
    # every `widom` call rather than deduplicated in `FrameworkBatch` itself.
    m = reach0[s]
    n1 = n[1]; n2 = n[2]; n3 = n[3]
    m1 = m[1]; m2 = m[2]; m3 = m[3]
    flag = zero(UInt8)
    base = (s - 1) * N * ntypes
    for a in 1:N
        site_pos = pos + gsites[a]
        f = invA * site_pos
        h1 = home_cell_dev(wrap_frac(f[1]), n1)
        h2 = home_cell_dev(wrap_frac(f[2]), n2)
        h3 = home_cell_dev(wrap_frac(f[3]), n3)
        start1, count1 = stencil_start_count(h1, m1, n1)
        start2, count2 = stencil_start_count(h2, m2, n2)
        start3, count3 = stencil_start_count(h3, m3, n3)
        for t3 in zero(Int32):(count3 - one(Int32))
            c3 = wrap_cell(start3 + t3, n3)
            for t2 in zero(Int32):(count2 - one(Int32))
                c2 = wrap_cell(start2 + t2, n2)
                for t1 in zero(Int32):(count1 - one(Int32))
                    c1 = wrap_cell(start1 + t1, n1)
                    c = cell_linear(c1, c2, c3, n1, n2)
                    j0 = a0 + cell_offsets[c + 1] + 1
                    j1 = a0 + cell_offsets[c + 2]
                    for j in j0:j1
                        Δ = minimum_image(A, invA, site_pos - batch.positions[j])
                        ht = batch.types[j]
                        r2 = dot(Δ, Δ)
                        idx = base + (a - 1) * ntypes + ht
                        r2 < rho2[idx] && (flag = one(UInt8))
                    end
                end
            end
        end
    end
    flags[i] = flag
end

# Phase 1 (the energy): reads each survivor's pose through `survivor[k]`, the global position of
# the `k`-th surviving insertion in the current chunk, and writes `ΔU` at that same global
# position — so `ΔU`'s other entries (rejected insertions) are left untouched, and `widom`'s host
# loop only ever reads them after checking that insertion's flag.
@kernel function widom_kernel!(ΔU, @Const(sys_of), @Const(rpos), @Const(quat), @Const(survivor), batch, guest)
    k = @index(Global)
    i = survivor[k]
    s = sys_of[i]
    fw = batch.framework_of[s]
    a0 = batch.atom_offsets[fw]
    natoms = batch.atom_offsets[fw + 1] - a0
    k0 = batch.k_offsets[fw] + 1
    k1 = batch.k_offsets[fw + 1]
    A = batch.cells[fw]
    invA = batch.invcells[fw]
    pos = A * rpos[i]
    e = insertion_energy(
        pos, quat[i], guest, batch.sigma, batch.epsilon, batch.cutoff, batch.ewald_cutoff,
        batch.positions, batch.types, batch.charges, a0, natoms,
        A, invA, batch.alphas[fw], view(batch.ks, k0:k1), view(batch.kprefactor, k0:k1), view(batch.Shost, k0:k1)
    )
    ΔU[i] = e + batch.constant_offset[fw]
end

# Rejection radii ρ_at² and phase-0 stencil half-widths for one `widom` call at temperature
# `kT`: both depend on temperature through the underflow margin
# `(θ+2)·kT + safety + B_s − c_s`, even though `batch.bs` and `batch.kmin` themselves do not,
# so both are rebuilt fresh here on every call rather than stored in `FrameworkBatch`.
#
# `θ` is `theta_F(Float64)`, regardless of `F`: `widom` accumulates every insertion's Boltzmann
# weight in Float64 before converting its final results to `F`, so a pose flagged here must be
# provably zero weight in that same Float64 arithmetic, not in `F`'s (a smaller `F`-only
# threshold would flag poses whose Float64 weight is small but not zero).
#
# `safety = 2·n·eps(F)·(B_s + |c_s|) + 4e-6·B_s` bounds the gap between the ideal, exact-formula
# `ΔU` the rejection rule reasons about and the actual floating-point value `insertion_energy`
# computes: recursive summation of `n` terms of magnitude at most `B_s + |c_s|` (every pair term
# and the reciprocal sum are bounded by `B_s`, plus the pose-independent `c_s`) has rounding
# error at most `(n-1)·u·Σ|x_i|` with unit roundoff `u = eps(F)/2`, so `2·n·eps(F)·(B_s+|c_s|)`
# covers it with margin; `n = N_sites·natoms_s + nk_s + 8` counts the real-space pair terms, the
# reciprocal-space terms, and a handful of pose-independent additions. The `4e-6·B_s` term
# additionally covers `pair_erfc_dev`'s own approximation error relative to the true `erfc`
# (measured up to `1.51e-6` in Float32 over `[0, PAIR_ERFC_XMAX]`; `4e-6` leaves margin), applied
# once per Coulomb term and so also proportional to the sum's magnitude. Both terms use `eps(F)`
# because `insertion_energy` sums them on the device in `F`. Both terms are added so that a
# rejected insertion's ideal (bound) energy clears `(θ+2)·kT` even after this error is subtracted
# back out. `guest` must already carry compact type indices (`batch.guest_types`). A system whose
# `bs` is `Inf` gets an infinite margin, and `find_rho2` returns `0` for every one of its entries,
# disabling rejection for that system.
function build_rejection_tables(batch::FrameworkBatch{F}, guest::Guest{F, N}, kT::F) where {F, N}
    ntypes = size(batch.sigma, 1)
    θ = F(theta_F(Float64))
    rho2 = zeros(F, batch.nsys * N * ntypes)
    reach0 = Vector{SVector{3, Int32}}(undef, batch.nsys)
    # One memo `Dict` per thread, keyed on `find_rho2`'s own arguments `(σ, ε, kmin_at, margin)`:
    # a batch of many identical tiled systems (`bench/widom_scaling.jl`) shares the same margin
    # and per-type σ/ε/kmin across systems, so a system already seen by the same thread costs one
    # lookup instead of a fresh bisection. Per-thread, not shared, since `Dict` is not safe for
    # concurrent writes from `Threads.@threads` below; each iteration writes only its own system's
    # slots of `rho2`/`reach0`, so the threaded loop itself needs no other synchronization.
    memos = [Dict{NTuple{4, F}, F}() for _ in 1:Threads.maxthreadid()]
    # `:static` schedule: the memo is indexed by `threadid()`, which is fixed per iteration only
    # under the static schedule.
    Threads.@threads :static for s in 1:batch.nsys
        memo = memos[Threads.threadid()]
        fw = batch.framework_of[s]
        Bs = batch.bs[fw]
        cs = batch.constant_offset[fw]
        natoms_s = batch.atom_offsets[fw + 1] - batch.atom_offsets[fw]
        nk_s = batch.k_offsets[fw + 1] - batch.k_offsets[fw]
        n = N * natoms_s + nk_s + 8
        safety = 2 * n * eps(F) * (Bs + abs(cs)) + F(4.0e-6) * Bs
        margin = isinf(Bs) ? F(Inf) : (θ + 2) * kT + safety + Bs - cs
        margin > zero(F) || throw(
            ArgumentError(
                "build_rejection_tables: system $s has margin=$margin <= 0 (Bs=$Bs, safety=$safety, " *
                    "constant_offset=$cs, kT=$kT, theta_F=$θ); no valid rejection radius exists"
            )
        )
        rmax = zero(F)
        # `rho2` stores one slice per SYSTEM (`hardcore_kernel!` indexes it by `s`), but the values
        # themselves depend only on system `s`'s FRAMEWORK (`kmin`, deduplicated in `FrameworkBatch`);
        # `base_fw` reads `kmin`, `base_s` writes `rho2`.
        base_fw = (fw - 1) * N * ntypes
        base_s = (s - 1) * N * ntypes
        for a in 1:N, t in 1:ntypes
            gt = guest.types[a]
            σ = batch.sigma[gt, t]
            ε = batch.epsilon[gt, t]
            kmin_at = batch.kmin[base_fw + (a - 1) * ntypes + t]
            r2 = get!(memo, (σ, ε, kmin_at, margin)) do
                find_rho2(σ, ε, kmin_at, margin, batch.cutoff)
            end
            rho2[base_s + (a - 1) * ntypes + t] = r2
            rmax = max(rmax, r2)
        end
        L = perpendicular_lengths(batch.cells[fw])
        reach0[s] = stencil_reaches(L, batch.ncells[fw], sqrt(rmax))
    end
    return rho2, reach0, ntypes
end

"""
    widom(batch::FrameworkBatch, guest::Guest; T, ninsert, backend = CPU(), seed = 0,
          chunk = 2^16, nblocks = 10, run = nothing) -> Vector{WidomResult}

Widom test-particle insertion at temperature `T` (K, or any `Unitful.Temperature`; `src/units.jl`'s
`ustrip_maybe`): `ninsert` random poses per system give
the Boltzmann-weighted insertion average `W = ⟨exp(-ΔU/kT)⟩`, split into `nblocks` blocks for a
standard-error estimate, and reduced to a `WidomResult` per system in `batch`. Insertions are
generated and evaluated in chunks of `chunk` poses per `backend` kernel launch. `seed` sets the
random-pose generator. `guest` must be the same guest (by value) that `batch` was built from.
Each insertion's energy is computed on the device in `batch`'s float type, but its Boltzmann
weight accumulates on the host in Float64 regardless (`boltzmann_weight`), so a well far deeper
than Float32's overflow point (about 88.7 kT) is still reported correctly; `WidomResult`'s fields
are always `Float64`, independent of `batch`'s own float type, so a strongly binding site's `K_H`
is returned as a finite number rather than silently narrowed to `Inf`. `mu_ex`/`q_st` throw naming
the system if they come out non-finite, since both scale with the well depth itself and a
non-finite value there indicates a genuine problem rather than a legitimate range issue.

Each chunk runs two kernels: a phase-0 kernel flags every insertion whose guest sites all come
no closer than a rigorous rejection radius to every host atom of the matching type (E3's
hard-core rejection — see the efficiency design spec), and a phase-1 kernel computes the actual
energy for only the survivors. A rejected insertion's Boltzmann weight and energy-weighted
product are recorded as exactly `0.0` without computing its energy at all; since the rejection
radius is constructed so that `exp(-ΔU/kT)` is provably `0.0` in Float64 (the type `widom`
accumulates weights in) for every insertion it flags, `widom`'s results are identical to
computing every insertion's energy directly.

Insertion `g` of `1:ninsert` goes to system `mod1((g - 1) ÷ run + 1, nsys)`: `run` consecutive
insertions share a system before the assignment cycles to the next one, so device work-items
that are adjacent in `g` read the same framework's tables. `run` defaults to
`clamp((ninsert ÷ nsys) ÷ 4, 1, 256)` and can be overridden, subject to
`1 <= run <= ninsert ÷ nsys`. Each system's block statistics are drawn from its own sample
order, so one system's block boundaries do not depend on how many insertions any other system
receives.
"""
widom(batch::FrameworkBatch{F}, guest::Guest{F}; kwargs...) where {F} = _widom(batch, guest; reject = true, kwargs...)

# Test-only counterpart to `widom` that skips hard-core rejection entirely (every insertion's
# energy is computed directly): the oracle `widom` is checked against for exact (`==`) equality
# of results, since a rejected insertion's provably-zero weight must reproduce this path bit for
# bit. Not exported.
widom_singlephase(batch::FrameworkBatch{F}, guest::Guest{F}; kwargs...) where {F} = _widom(batch, guest; reject = false, kwargs...)

function _widom(
        batch::FrameworkBatch{F}, guest::Guest{F}; reject::Bool, T, ninsert::Integer, backend = CPU(), seed = 0,
        chunk::Integer = 2^16, nblocks::Integer = 10, run::Union{Nothing, Integer} = nothing
    ) where {F}
    require_single_species(batch, "widom")
    nblocks >= 2 || throw(ArgumentError("nblocks=$nblocks: at least two blocks are needed for a standard error"))
    chunk >= 1 || throw(ArgumentError("chunk=$chunk must be ≥ 1"))
    (
        guest.types == batch.guest_types_orig && guest.sites == batch.guest_sites_orig &&
            guest.charges == batch.guest_charges_orig
    ) || throw(
        ArgumentError(
            "guest passed to widom does not match the guest FrameworkBatch was built with: " *
                "passed types=$(guest.types), sites=$(guest.sites), charges=$(guest.charges); " *
                "batch types=$(batch.guest_types_orig), sites=$(batch.guest_sites_orig), charges=$(batch.guest_charges_orig); " *
                "build a new FrameworkBatch for a different guest"
        )
    )
    nsys = batch.nsys
    per = ninsert ÷ nsys
    runlen = if isnothing(run)
        default_run(ninsert, nsys)
    else
        run >= 1 || throw(ArgumentError("run=$run must be ≥ 1"))
        run <= per || throw(ArgumentError("run=$run must be ≤ per=$per (= ninsert ÷ nsys)"))
        Int(run)
    end
    ns = system_counts(ninsert, nsys, runlen)
    minimum(ns) >= 2 * nblocks || throw(
        ArgumentError(
            "ninsert=$ninsert, nsys=$nsys, run=$runlen: system $(argmin(ns)) gets only $(minimum(ns)) samples, " *
                "need at least 2·nblocks = $(2 * nblocks) per system"
        )
    )
    axes(batch.positions) == axes(batch.types) == axes(batch.charges) || throw(
        DimensionMismatch(
            "batch positions/types/charges must share axes: $(axes(batch.positions)) vs $(axes(batch.types)) vs $(axes(batch.charges))"
        )
    )
    axes(batch.ks) == axes(batch.kprefactor) == axes(batch.Shost) || throw(
        DimensionMismatch(
            "batch ks/kprefactor/Shost must share axes: $(axes(batch.ks)) vs $(axes(batch.kprefactor)) vs $(axes(batch.Shost))"
        )
    )
    nfw = nframeworks(batch)
    length(batch.ncells) == nfw || throw(
        DimensionMismatch("batch ncells must have one entry per framework (nframeworks=$nfw): $(length(batch.ncells))")
    )
    length(batch.cellgrid_offsets) == nfw + 1 || throw(
        DimensionMismatch(
            "batch cellgrid_offsets must have nframeworks+1=$(nfw + 1) entries, got $(length(batch.cellgrid_offsets))"
        )
    )
    batch.cellgrid_offsets[end] == length(batch.cell_offsets) || throw(
        DimensionMismatch(
            "batch cellgrid_offsets[end]=$(batch.cellgrid_offsets[end]) must equal " *
                "length(cell_offsets)=$(length(batch.cell_offsets))"
        )
    )
    for fw in 1:nfw
        g1 = batch.cellgrid_offsets[fw + 1]
        natoms_fw = batch.atom_offsets[fw + 1] - batch.atom_offsets[fw]
        batch.cell_offsets[g1] == natoms_fw || throw(
            DimensionMismatch(
                "framework $fw: last cell_offsets entry $(batch.cell_offsets[g1]) must equal its atom count $natoms_fw"
            )
        )
    end
    N = length(guest.sites)
    guest_compact = Guest{F, N}(guest.sites, SVector{N, Int}(batch.guest_types), guest.charges, guest.tc, guest.pc, guest.omega)
    kT = F(KB * ustrip_maybe(u"K", T))
    dbatch = adapt(backend, batch)
    rng = Xoshiro(seed)
    sys_of = Vector{Int32}(undef, chunk)
    rpos = Vector{SVector{3, F}}(undef, chunk)
    quat = Vector{SVector{4, F}}(undef, chunk)
    ΔU_h = Vector{F}(undef, chunk)
    flags = zeros(UInt8, chunk)
    survivor = Vector{Int32}(undef, chunk)
    dsys = adapt(backend, sys_of)
    drpos = adapt(backend, rpos)
    dquat = adapt(backend, quat)
    dΔU = adapt(backend, ΔU_h)
    dflags = adapt(backend, flags)
    dsurvivor = adapt(backend, survivor)
    rho2, reach0, ntypes = reject ? build_rejection_tables(batch, guest_compact, kT) : (F[], SVector{3, Int32}[], 0)
    drho2 = adapt(backend, rho2)
    dreach0 = adapt(backend, reach0)
    # Boltzmann weights accumulate in Float64 regardless of `F` (see `boltzmann_weight`); `_reduce`
    # reduces them into a `WidomResult`, whose fields stay `Float64` regardless of `F` too.
    sW = zeros(Float64, nsys, nblocks)
    sUW = zeros(Float64, nsys, nblocks)
    n = zeros(Int, nsys, nblocks)
    kern0 = hardcore_kernel!(backend)
    kern1 = widom_kernel!(backend)
    # Per-system count of insertions already accumulated: each system's blocks are drawn from
    # its own sample order, not from the interleaved global insertion index.
    seen = zeros(Int, nsys)
    # Floor division so the clamp below absorbs the remainder into the last block instead of
    # leaving it with zero samples (the guard above guarantees ns[s] >= 2·nblocks for every s).
    block_len = ns .÷ nblocks
    done = 0
    while done < ninsert
        m = min(chunk, ninsert - done)
        random_poses!(rng, view(sys_of, 1:m), view(rpos, 1:m), view(quat, 1:m), done + 1, runlen, nsys)
        copyto!(dsys, sys_of)
        copyto!(drpos, rpos)
        copyto!(dquat, quat)
        nsurv = 0
        if reject
            kern0(dflags, dsys, drpos, dquat, dbatch, guest_compact, drho2, dreach0, Int32(ntypes); ndrange = m)
            KernelAbstractions.synchronize(backend)
            copyto!(flags, dflags)
            for i in 1:m
                if iszero(flags[i])
                    nsurv += 1
                    survivor[nsurv] = i
                end
            end
        else
            fill!(view(flags, 1:m), 0x00)
            for i in 1:m
                survivor[i] = i
            end
            nsurv = m
        end
        # A chunk with no survivors launches nothing.
        if nsurv > 0
            copyto!(dsurvivor, survivor)
            kern1(dΔU, dsys, drpos, dquat, view(dsurvivor, 1:nsurv), dbatch, guest_compact; ndrange = nsurv)
            KernelAbstractions.synchronize(backend)
            copyto!(ΔU_h, dΔU)
        end
        for i in 1:m
            s = sys_of[i]
            seen[s] += 1
            blk = min(nblocks, (seen[s] - 1) ÷ block_len[s] + 1)
            w, uw = iszero(flags[i]) ? boltzmann_weight(ΔU_h[i], kT) : (0.0, 0.0)
            sW[s, blk] += w
            sUW[s, blk] += uw
            n[s, blk] += 1
        end
        done += m
    end
    return [_reduce(view(sW, s, :), view(sUW, s, :), view(n, s, :), kT, batch.volumes[batch.framework_of[s]], s) for s in 1:nsys]
end

# Block-averaged mean and standard error of the Widom weight W and the energy-weighted
# average UW = ⟨ΔU·exp(-ΔU/kT)⟩, propagated through μ_ex = -kT log W, K_H = V·W/kT and
# q_st = kT - UW/W via the delta method (first-order error propagation of a ratio of means).
# `sW`/`sUW` accumulate in Float64 (see `boltzmann_weight`); this runs the whole reduction in
# Float64 and returns every field in Float64 (`WidomResult`'s fields are Float64 regardless of
# `FrameworkBatch`'s own float type). `kT`/`V` arrive in whatever type the caller holds them in
# (`FrameworkBatch`/`widom`'s own `kT`), so they are converted to Float64 here.
function _reduce(sW, sUW, n, kT, V, s::Integer)
    nb = length(sW)
    all(>(0), n) || throw(ArgumentError("block $(findfirst(iszero, n)) of $nb has zero samples"))
    kT64, V64 = Float64(kT), Float64(V)
    mW = sW ./ n
    mUW = sUW ./ n
    W = sum(sW) / sum(n)
    UW = sum(sUW) / sum(n)
    isfinite(W) && isfinite(UW) || throw(
        ArgumentError(
            "system $s: Boltzmann accumulation overflowed Float64 (W=$W, UW=$UW); an insertion " *
                "energy below about -709·kT was sampled"
        )
    )
    varW = sum(abs2, mW .- W) / (nb - 1)
    varUW = sum(abs2, mUW .- UW) / (nb - 1)
    cov = sum((mW .- W) .* (mUW .- UW)) / (nb - 1)
    semW = sqrt(varW / nb)
    ratio = UW / W
    var_ratio = iszero(UW) ? 0.0 : ratio^2 * (varUW / UW^2 + varW / W^2 - 2cov / (UW * W)) / nb
    # The first-order delta method can return a negative variance when the block covariance
    # term dominates; the true variance is non-negative, so clamp at zero.
    #
    # mu_ex and q_st scale with the well depth itself (order a few eV even for a very favorable
    # site), so a non-finite value indicates a genuine problem and throws rather than silently
    # returning `±Inf`/`NaN`. The other four fields are not held to the same standard: K_H/K_H_err
    # scale with W itself, i.e. with exp(well depth/kT), and so can legitimately be astronomically
    # large for a strongly binding site (an enormous Henry's constant represents an insertion
    # probability too large to distinguish from certainty, not a computation error); mu_ex_err/
    # q_st_err are a delta-method error propagation through a ratio of block means, which can
    # diverge to `Inf`/`NaN` when a system's samples are too few or too skewed to bound its own
    # uncertainty, a property of the estimator rather than of any float type.
    mu_ex = -kT64 * log(W)
    q_st = kT64 - ratio
    for (name, v) in ((:mu_ex, mu_ex), (:q_st, q_st))
        isfinite(v) || throw(ArgumentError("system $s: $name = $v is not finite"))
    end
    return WidomResult(
        mu_ex, kT64 * semW / W, V64 * W / kT64, V64 * semW / kT64,
        q_st, sqrt(max(var_ratio, 0.0)), sum(n), nb
    )
end
