# Peng-Robinson fugacity from a guest's critical temperature, critical pressure and acentric
# factor (`Guest.tc`/`.pc`/`.omega`, `src/forcefield.jl`, read from a guest YAML file and stored
# but otherwise unused until this file). A μVT move's acceptance ratio (design doc §1.2) needs the
# fugacity `f` a reservoir at pressure `P` and temperature `T` would have if it behaved ideally at
# that chemical potential (the fugacity section of
# `docs/superpowers/specs/2026-09-27-milestone-c-gcmc.md`); this runs once per system per run, at
# the host, so a plainly readable cubic solve is preferred over a device-kernel one.

# Real and complex roots of the monic cubic `Z^3 + c2*Z^2 + c1*Z + c0 = 0`, always as three complex
# values (a real root has zero imaginary part to rounding) so the return type does not depend on
# how many of them are real: Cardano's formula when one root is real and two are complex
# conjugates, the trigonometric form (the "casus irreducibilis", avoiding complex arithmetic
# entirely) when all three are real. Standard depressed-cubic derivation: substituting
# `Z = t - c2/3` gives `t^3 + p*t + q = 0` with `p = c1 - c2^2/3`, `q = 2*c2^3/27 - c2*c1/3 + c0`,
# discriminant `Δ = (q/2)^2 + (p/3)^3`.
function cubic_roots(c2::T, c1::T, c0::T) where {T <: AbstractFloat}
    p = c1 - c2^2 / 3
    q = 2 * c2^3 / 27 - c2 * c1 / 3 + c0
    shift = c2 / 3
    Δ = (q / 2)^2 + (p / 3)^3
    if Δ >= zero(T)
        s = sqrt(Δ)
        u = cbrt(-q / 2 + s)
        v = cbrt(-q / 2 - s)
        z1 = u + v - shift
        re23 = -(u + v) / 2 - shift
        im23 = (u - v) * sqrt(T(3)) / 2
        return SVector(Complex(z1), Complex(re23, im23), Complex(re23, -im23))
    else
        r = sqrt(-p^3 / 27)
        θ = acos(clamp(-q / (2r), -one(T), one(T)))
        m = 2 * sqrt(-p / 3)
        z1 = m * cos(θ / 3) - shift
        z2 = m * cos((θ + 2 * T(π)) / 3) - shift
        z3 = m * cos((θ + 4 * T(π)) / 3) - shift
        return SVector(Complex(z1), Complex(z2), Complex(z3))
    end
end

"""
    peng_robinson_fugacity(P, Tgas, tc, pc, omega, y, k) -> (; f, phi, Z)

Peng-Robinson fugacities of the components of a gas mixture at total pressure `P` and temperature
`Tgas`. `tc`, `pc`, `omega` are the components' critical temperatures, critical pressures and
acentric factors, `y` their mole fractions (non-negative, summing to 1) and `k` the symmetric-by-
convention `n × n` binary interaction matrix. Returns vectors `f` (same units as `P`), `phi = f ./
(y .* P)` and `Z`, one entry per component.

One-fluid van der Waals mixing: `a_ij = (1 - k_ij) sqrt(a_i a_j)`, `b = Σ y_i b_i`,
`a = Σ y_i y_j a_ij`, each component's dimensionless parameters built from its own reduced
pressure and temperature. As in kUPS, each component takes the cubic root, among those real with
`Z > B`, that minimizes its own `ln phi_i`, so `Z` can differ between components, and
`f_i = y_i phi_i P`.

Throws `ArgumentError` for non-positive `P`, `Tgas`, `tc`, `pc`, negative `y` or `y` not summing
to 1, and `DimensionMismatch` for inconsistent lengths.
"""
function peng_robinson_fugacity(
        P::T, Tgas::T, tc::AbstractVector{T}, pc::AbstractVector{T}, omega::AbstractVector{T},
        y::AbstractVector{T}, k::AbstractMatrix{T}
    ) where {T <: AbstractFloat}
    Base.require_one_based_indexing(tc, pc, omega, y, k)
    n = length(tc)
    (length(pc) == n && length(omega) == n && length(y) == n && size(k) == (n, n)) ||
        throw(DimensionMismatch("tc, pc, omega, y must have length $n and k must be $n×$n"))
    P > zero(T) || throw(ArgumentError("peng_robinson_fugacity: P=$P must be positive"))
    Tgas > zero(T) || throw(ArgumentError("peng_robinson_fugacity: Tgas=$Tgas must be positive"))
    all(>(zero(T)), tc) || throw(ArgumentError("peng_robinson_fugacity: tc=$tc must be positive"))
    all(>(zero(T)), pc) || throw(ArgumentError("peng_robinson_fugacity: pc=$pc must be positive"))
    (all(>=(zero(T)), y) && isapprox(sum(y), one(T); atol = 100 * eps(T))) ||
        throw(ArgumentError("peng_robinson_fugacity: y=$y must be non-negative and sum to 1"))

    Pr = P ./ pc
    Tr = Tgas ./ tc
    m = @. T(0.37464) + T(1.54226) * omega - T(0.26992) * omega^2
    sqrt_alpha = @. 1 + m * (1 - sqrt(Tr))
    Ai = @. T(0.45724) * Pr / Tr^2 * sqrt_alpha^2
    Bi = @. T(0.0778) * Pr / Tr
    Aij = @. (1 - k) * sqrt(Ai * Ai')
    Aijy = Aij * y # Σ_j A_ij y_j
    B = sum(y .* Bi)
    A = sum(y .* Aijy)

    roots = cubic_roots(B - 1, A - 3 * B^2 - 2 * B, -(A * B - B^2 - B^3))
    # `eps(T)^(1/2)` bounds the rounding noise on a real root's (nominally zero) imaginary part;
    # `eps(T)^(3/4)` is the strictly-positive margin `Z` needs over `B` for `log(Z - B)` to stay
    # finite and well-scaled.
    tol_im = sqrt(eps(T))
    tol_re = eps(T)^T(3 / 4)
    valid = [real(r) for r in roots if abs(imag(r)) < tol_im && real(r) > B + tol_re]
    isempty(valid) && throw(
        ArgumentError(
            "peng_robinson_fugacity: no root has Z > B (an unphysical state point) at " *
                "P=$P, Tgas=$Tgas, tc=$tc, pc=$pc, omega=$omega, y=$y"
        )
    )

    sq2 = sqrt(T(2))
    lnphi_at(i, Z) = (Bi[i] / B) * (Z - 1) - log(Z - B) -
        A / (2 * sq2 * B) * (2 * Aijy[i] / A - Bi[i] / B) *
        log((Z + (1 + sq2) * B) / (Z + (1 - sq2) * B))
    Z = similar(Bi)
    lnphi = similar(Bi)
    for i in eachindex(Bi)
        lnphi[i], j = findmin(Zc -> lnphi_at(i, Zc), valid)
        Z[i] = valid[j]
    end
    phi = exp.(lnphi)
    return (f = phi .* y .* P, phi = phi, Z = Z)
end

"""
    peng_robinson_fugacity(P, Tgas, tc, pc, omega) -> (; f, phi, Z)
    peng_robinson_fugacity(P, Tgas, guest::Guest) -> (; f, phi, Z)

Peng-Robinson fugacity `f` (same pressure units as `P`), fugacity coefficient `phi = f/P`, and
compressibility factor `Z` for a pure gas at pressure `P` and temperature `Tgas`, from its critical
temperature `tc`, critical pressure `pc` and acentric factor `omega` (`Guest`'s fields). This is the
one-component case of the mixture method. Unlike kUPS, which returns `log(f)`, this returns
`f`/`phi` directly (what a μVT move's acceptance ratio needs); `phi = exp(ln_phi)` can overflow
`Inf` for `P`/`Tgas`/`omega` combinations far outside any real gas's, where kUPS's log-domain
result would stay finite.

The Peng-Robinson equation of state is a cubic in `Z`. Above the critical temperature it has one
real root; below it, over a range of pressures where liquid and vapor coexist, it has three. Of the
roots with `Z > B` (the only ones for which `log(Z - B)`, hence the fugacity coefficient, is
finite), this picks the one with the LOWEST fugacity coefficient — equivalently the lowest Gibbs
free energy, the thermodynamically stable phase at `(P, Tgas)` — matching kUPS's own selection
(`mcmc/fugacity.py`, itself following RASPA2's `equations_of_state.c`) and Peng & Robinson's
original phase-stability criterion.

This is NOT always the largest root: at a pressure above the liquid-vapor coexistence pressure for
a subcritical `Tgas`, the SMALLEST valid root (the liquid-like density) has the lower fugacity
coefficient and is selected instead — pinned directly against kUPS at exactly such a point in
`fugacity_tests.jl` ("three real roots, above the coexistence pressure, selects the liquid
branch").

Throws `ArgumentError` for a non-positive `P`, `Tgas`, `tc` or `pc`, and if no root has `Z > B`.
That second case cannot happen for positive `P`/`Tgas`/`tc`/`pc` (any acentric factor): the cubic's
value at `Z = B` is identically `-2*B^2` regardless of `A`, and it is a monic cubic (so it goes to
`+Inf` as `Z -> Inf`), so a real root strictly above `B` always exists by the intermediate value
theorem. This check is a defensive fail-fast against non-finite coefficients (overflow from an
extreme input) rather than a reachable branch for physically sensible arguments.
"""
function peng_robinson_fugacity(P::T, Tgas::T, tc::T, pc::T, omega::T) where {T <: AbstractFloat}
    r = peng_robinson_fugacity(P, Tgas, [tc], [pc], [omega], [one(T)], fill(zero(T), 1, 1))
    return (f = only(r.f), phi = only(r.phi), Z = only(r.Z))
end

peng_robinson_fugacity(P, Tgas, guest::Guest{T}) where {T} =
    peng_robinson_fugacity(T(P), T(Tgas), guest.tc, guest.pc, guest.omega)
