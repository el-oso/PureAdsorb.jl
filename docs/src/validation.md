# Validation

## Oracles

Each test item below is a `@testitem` under `test/`, run through TestItemRunner.

| What | Where | Check |
|---|---|---|
| Madelung constant of NaCl | `ewald_tests.jl` | Ewald energy of an ionic NaCl lattice against the analytic Madelung constant −1.747565 (per ion pair), at two cutoff/precision combinations; rtol 1e-5 |
| α-independence | `ewald_tests.jl` | The same charge configuration's Ewald energy, computed at three different cutoffs (hence three different α), agrees to rtol 1e-6 |
| `erfc_dev` vs `SpecialFunctions.erfc` | `ewald_tests.jl` | The Chebyshev-fit `erfc_dev` matches `SpecialFunctions.erfc` for x ∈ [0, 6] (rtol 1e-11), at x = 8 (rtol 1e-9), and for a negative argument |
| k-vector enumeration vs brute force | `ewald_tests.jl` | On the RUBTAK triclinic cell, `kvectors`' lattice-vector-length bound is checked against an explicit brute-force search over a wider integer range: equal vector count and equal total weight; also confirms the perpendicular-length bound would under-count on this cell |
| Minimum image vs brute-force image search | `cell_tests.jl` | `minimum_image` against the minimum over the ±2 image shell, 2000 random displacements in a scaled triclinic cell, whenever the true minimum is inside the cutoff |
| Insertion energy vs full-system Ewald difference | `energy_tests.jl` | `insertion_energy` for one random pose against a from-scratch Ewald energy difference (system + guest) − (system alone), decomposed by hand into LJ + Coulomb − self − exclusion − net terms; rtol 1e-8. A second item repeats this with independent LJ (6 Å) and Ewald (12 Å) cutoffs |
| Empty box | `widom_tests.jl` | In an empty framework, μ_ex ≈ 0 (atol 1e-12), K_H ≈ V/k_BT and q_st ≈ k_BT (ideal-gas limits); a Float32 variant checks every result field stays `Float32` |
| Remainder-sized insertion counts | `widom_tests.jl` | `ninsert` values that don't divide evenly into `nblocks`, for one and for two systems, leave every block with at least one sample and finite standard errors |
| Single LJ atom vs radial integral | `widom_tests.jl` | One fixed LJ atom, 4,000,000 insertions (20 blocks); the resulting ⟨W⟩ is compared to `QuadGK`'s numerical integral of `1 - exp(-βu(r))` over r, requiring agreement within 4 standard errors |
| CPU vs GPU agreement | `gpu_tests.jl` (tag `:gpu`) | The same random poses (same seed) run through `widom` on the CPU backend and on a functional CUDA or AMDGPU backend must agree to rtol 1e-10 in μ_ex, K_H and q_st |
| Generic indexing | `generic_tests.jl` | `ForceField`, `tail_delta`, `kvectors`/`structure_factor` and `ewald_energy` accept `OffsetArray`- and `view`-wrapped inputs; mismatched-length inputs raise `DimensionMismatch` |
| StrictMode audit | `bench/audit.jl` | `insertion_energy` (Float64 and Float32), `minimum_image`, `rotate` and `erfc_dev` are gated on `:typestable` and `:noalloc`; `STRICT_MODE=fast` (default) is a value-free heuristic scan, `STRICT_MODE=full` backs the same guarantees with AllocCheck and JET as the pre-merge gate |
| Cross-code reference | `reference_tests.jl` (tag `:slow`) | RUBTAK + CO2 against the kUPS numbers below, within 3 combined standard errors |
| Peng–Robinson fugacity vs kUPS | `fugacity_tests.jl` | CO2 and methane, temperatures 0.6–2× critical, pressures 1 Pa to 5× critical pressure: `Z` and `f` agree with kUPS's own module to 1e-10 relative; the ideal-gas limit `φ → 1` as `P → 0`; a three-real-root state point (below the critical temperature) pins the LIQUID-branch (smallest-root) selection against kUPS |
| Ideal-gas anchors (Loschmidt, kUPS's own example) | `ideal_gas_tests.jl` | With guest–host and guest–guest interactions switched off (a single ε=0 LJ type, `tail=false`, zero guest charges — checked directly, not assumed), an ideal-gas μVT chain's mean and variance of `N`, from 1500–3000 independent single-system replicas, match `⟨N⟩ = fV/k_BT` and Poisson `\mathrm{Var}(N)=⟨N⟩` within 5 standard errors at two PHYSICALLY anchored state points computed independently of the code under test: Loschmidt's number (1 atm, 273.15 K, ⟨N⟩=1 in 37,219 ų) and kUPS's own example point (1e4 Pa, 298.15 K, RUBTAK 3×3×3's 61,457 ų giving ⟨N⟩=0.1493) |
| The fugacity path exercises the equation of state | `ideal_gas_tests.jl` | Same ideal-gas chain, real CO2 critical constants, 298 K and 5e6 Pa (φ well below 1): the chain's mean `N` matches `φPV/k_BT` within 5 SE and misses the "used raw `P` instead of `f`" alternative by more than 5 SE — a state point where the two predictions differ by about 20%, not a regime where they coincide by chance |
| R2 merged Henry's-law / detailed-balance test | `henry_detailed_balance_tests.jl` (tag `:gpu`) | With real interactions on, `P(N+1)/P(N) = (fV/((N+1)k_BT))\langle\exp(-\Delta U_{\mathrm{ins}}/k_BT)\rangle_N` (`docs/src/theory.md`'s acceptance-ratio derivation) checked at every well-sampled loading `N` in one run, RUBTAK 3×3×3 + CO2 at 500 Pa (inside the Henry-linear regime, confirmed by a separate two-pressure isotherm check): every loading agrees within 4 combined standard errors, and the `N=0` value agrees with Milestone A's independently-computed Henry coefficient within 5 combined SE. A companion test perturbs the chain's own insertion/deletion fugacity by ×1.5 (leaving the comparison's target fugacity unperturbed) and confirms every well-sampled loading then fails by more than 3σ, with the recovered ratio matching the injected 1.5× factor — demonstrating the test's own discriminating power, not just that it can pass |

### CPU-vs-GPU relative differences

Measured on the RTX 3050 (CUDA backend), same seed, same insertion count, against the CPU
backend:

| Quantity | Relative difference |
|---|---|
| μ_ex | 4.0e-16 |
| K_H | 1.4e-15 |
| q_st | 2.2e-16 |

All at the level of a few floating-point epsilons — the two backends run the same generic
Julia energy and reduction code, compiled per backend by KernelAbstractions, so this is
agreement to the last bit rather than a statistical tolerance.

## Cross-code comparison against kUPS

RUBTAK 3×3×3, CO2, 298.15 K, 12 Å real-space and Ewald cutoffs, Ewald precision 1e-6, one
million insertions, seed 42, 20 blocks. The host CIF, force field and guest YAML files are
copied unchanged (byte-identical) from kUPS's own examples at commit `e183c9a` (`data/NOTICE`). kUPS v1.1.0 states the same values with explicit units.

| Quantity | PureAdsorb | kUPS | Combined SE | Deviation |
|---|---|---|---|---|
| μ_ex (eV) | −0.1436469 ± 0.0002190 | −0.1432013 ± 0.0002226 | 0.0003122 | 1.43 σ |
| K_H (Å³/eV) | 6.410606e8 ± 5.4634e6 | 6.300389e8 ± 5.4584e6 | 7.723e6 | 1.43 σ |
| q_st (eV) | 0.2629070 ± 0.0002836 | 0.2623186 ± 0.0003429 | 0.0004450 | 1.32 σ |

PureAdsorb's numbers above are seed 42 of `bench/results/verify_20261217/` (commit `bd09ae1`, RTX 4070, Float64), the exact case the package's own `:slow`-tagged
reference test runs; kUPS's are `test/reference/rubtak_co2_kups.json` (kUPS commit
`e183c9aae820b8c98333f8f9ac27a7ac9cfa213d`, RTX 3050, driver 615.71.09). The kUPS rows of this table are from `e183c9a`, not v1.1.0; see the note below.

All three quantities agree within about 1.4 combined standard errors. Because all three are
computed from the same set of insertions in each code, their deviations from each other are
correlated rather than independent draws — a single set of Widom samples that happens to run
slightly high or low in one code moves μ_ex, K_H and q_st together. The reference test's
acceptance criterion is 3 combined standard errors, so this run passes with room to spare.

**Agreement with kUPS v1.1.0.** The same case was re-run with kUPS v1.1.0 (commit `7bbe7f7`,
JAX 0.10.0, RTX 4070): 1000 cycles × 1000 insertions (1,000,000 insertions), 250 blocks, five
seeds (`bench/results/verify_20261215/t1b_kups.log` for seed 42 and
`bench/results/verify_20261217/t1b_kups_seed{1,2,3,4}.log`). Each value is the run's mean ± its
own block-averaging standard error.

| Seed | μ_ex (eV) | K_H (Å³/eV) | q_st (eV) |
|---|---|---|---|
| 1 | −0.14319 ± 0.00022 | 6.298e8 ± 5.3e6 | 0.26229 ± 0.00034 |
| 2 | −0.14297 ± 0.00021 | 6.245e8 ± 5.2e6 | 0.26234 ± 0.00030 |
| 3 | −0.14342 ± 0.00022 | 6.353e8 ± 5.4e6 | 0.26277 ± 0.00031 |
| 4 | −0.14314 ± 0.00023 | 6.286e8 ± 5.5e6 | 0.26232 ± 0.00033 |
| 42 | −0.14291 ± 0.00021 | 6.229e8 ± 5.1e6 | 0.26214 ± 0.00030 |
| mean | −0.14313 | 6.282e8 | 0.26237 |
| SD across seeds | 0.00020 | 4.9e6 | 0.00024 |
| mean per-run SE | 0.00022 | 5.3e6 | 0.00032 |

The across-seed SD is 0.92, 0.92 and 0.74 times the mean per-run standard error for μ_ex, K_H
and q_st, so the per-run error bars are consistent with the seed-to-seed scatter. Seed 42 is
not an outlier.

PureAdsorb on the same case (commit `bd09ae1`, RTX 4070, Float64, 1,000,000 insertions, 20
blocks, seeds 1, 2, 3, 4, 42; one JSON per seed in `bench/results/verify_20261217/`). Each value
is the run's mean ± its own block-averaging standard error.

| Seed | μ_ex (eV) | K_H (Å³/eV) | q_st (eV) |
|---|---|---|---|
| 1 | −0.14321 ± 0.00024 | 6.304e8 ± 5.8e6 | 0.26252 ± 0.00034 |
| 2 | −0.14331 ± 0.00021 | 6.327e8 ± 5.1e6 | 0.26233 ± 0.00029 |
| 3 | −0.14351 ± 0.00025 | 6.377e8 ± 6.1e6 | 0.26257 ± 0.00029 |
| 4 | −0.14323 ± 0.00016 | 6.308e8 ± 4.0e6 | 0.26275 ± 0.00030 |
| 42 | −0.14365 ± 0.00022 | 6.411e8 ± 5.5e6 | 0.26291 ± 0.00028 |
| mean | −0.14338 | 6.345e8 | 0.26262 |
| SD across seeds | 0.00019 | 4.7e6 | 0.00022 |
| mean per-run SE | 0.00021 | 5.3e6 | 0.00030 |

The across-seed SD is 0.88, 0.88 and 0.73 times the mean per-run standard error for μ_ex, K_H
and q_st.

Five seeds against five seeds, the difference of the means (PureAdsorb − kUPS) divided by
√(SD_PureAdsorb²/5 + SD_kUPS²/5):

| Quantity | Difference of means | Distance |
|---|---|---|
| μ_ex (eV) | −0.00026 | 2.08 σ |
| K_H (Å³/eV) | +6.3e6 | 2.08 σ |
| q_st (eV) | +0.00025 | 1.70 σ |

PureAdsorb has the larger |μ_ex| and is above kUPS in K_H and q_st. All three distances are
below the 3-standard-error acceptance criterion; they are larger than the 1.3 to 1.4 found
against `e183c9a` with seed 42 alone (table above). Seed 42 alone against the five kUPS seeds is
2.6, 2.6 and 2.3 across-seed kUPS SDs from the kUPS means. The cause of the offset was not
investigated.

The two codes use slightly different physical constants. kUPS v1.1.0 uses the CODATA 2018
(2019 SI) values k_B = 1.380649e-23 J/K and e = 1.602176634e-19 C
(`src/kups/core/units/constants.py`); PureAdsorb uses the CODATA 2014 values 1.38064852e-23 J/K
and 1.6021766208e-19 C (`src/constants.jl`). The relative difference in k_B/e is 3.4e-7 (k_B
differs by 3.5e-7 and e by 8e-9), which is far smaller than the relative statistical
error of these runs (1.5e-3 in μ_ex, 8e-3 in K_H).

## Milestone B (NVT) validation ladder

Internal checks (the energy audit, `audit_energy!`, and reversibility) come first; they find
bugs that cross-code agreement can hide. `audit_energy!`'s tolerance is derived from Higham's
recursive-summation bound applied to the actual per-move rounding scale that accumulates in
`SystemState.sk_abs_accum`/`energy_abs_accum`, not to the running total's own magnitude, which
cancellation can make far smaller than the terms that produced it (`src/audit.jl`). Measured
false-positive rate on a clean chain over 15 fresh seeds at 10, 100, 500, 3,000, 5,000 and 10,000
accepted moves, both precisions: 0/15 at every checkpoint.

**B0 — `N = 0` reproduces Milestone A.** `run_nvt!` at `N=0` agrees with `widom_singlephase` to
`rtol = 1e-10` in μ_ex, K_H and q_st — not bit-for-bit: this milestone's cycle-based block
averaging groups the same per-insertion Boltzmann weights differently from Milestone A's
insertion-based blocking, so the two estimators' totals agree to floating-point rounding rather
than bit for bit, the same standard this project already applies to other independently-grouped
floating-point sums.

**B1 — pure guest–guest, kUPS's `examples/nvt_co2_pressure_test.yaml`.** 50 CO2 in a 30 Å cubic
box whose only host site is non-interacting (`exchange_prob: 0`), so the host contributes
identically zero and the comparison isolates guest–guest Lennard-Jones and Ewald. Mean total
energy agrees to 0.05 combined standard errors (both codes' own block-averaged SEM; kUPS's
`optimal_block_average` and this package's fixed block count are different rules, so neither
claims agreement tighter than the looser of the two). Acceptance rates differ in translation
(82.8% here vs 54.6% for kUPS) because kUPS's step sizes adapt toward a 50% target continuously
(R4) while this package freezes them after warmup — a known, deliberate divergence, not an error;
rotation and reinsertion rates land close (kUPS never actually tunes reinsertion's step, Task 1
finding #2).

**Float32 vs Float64 (B1).** Same case, same seed: mean energy differs by 0.68 combined standard
errors — no statistically significant Float32 bias detected. The design's own estimate was about
0.005 kT of rounding error per move; this measurement, not the estimate, is what decides whether
the Float32 row is publishable.

**B2 — host and guests together.** RUBTAK 3×3×3 with 50 CO2, `exchange_prob: 0`, written in
kUPS's own config schema. kUPS's own reported energy is the FULL system energy (it computes
`U_host-host`; this package's `total_energy` never does, since that term is a constant that
cancels in every difference and plays no role in an absolute value either). Comparing against
kUPS's own `energy(N=50) - energy(N=0)` for the same host, mean guest-dependent energy agrees to
0.05 combined standard errors.

**Widom along the chain has no kUPS counterpart (R5).** No kUPS example runs N-guest NVT and
Widom together: its Widom entry point (`mcmc_widom.py`) uses a different config class from the
one that runs the NVT example (`mcmc_rigid.py`), and its only Widom example has zero guests. This
piece is validated instead against an independent, non-incremental oracle: a literal Ewald sum
(`ewald_energy`) over every host-plus-guest position, computed once before and once after
appending the test guest — never touching the incremental `Sk` machinery under test. A single
fixed pose does not match exactly: `FrameworkBatch.constant_offset` folds in an
orientation-AVERAGED reciprocal self term (`self_mean`), not the exact per-orientation value, so
any one insertion carries a real error bounded by `self_term_halfrange`. Since `self_mean` is
defined as exactly the average of the true per-orientation value, this error has zero mean and
washes out in a Boltzmann-weighted average over enough random poses — the same quantity Widom's
own μ_ex accumulates — so that average, not a single pose, is what this validates: agreement to
better than 0.001 combined standard errors for both an empty-box-plus-guests and a
RUBTAK-plus-guests configuration (`test/nvt_tests.jl`).

Every number and its provenance is in `bench/results/README.md`'s "Milestone B validation ladder"
section and the JSON files it cites.

## Milestone C (GCMC) validation ladder

A grand canonical chain can be wrong in a way no energy check detects: the energies are computed
correctly and only the ACCEPTANCE RATIO is wrong, which produces a stable, audit-passing chain
that converges to the wrong loading (`docs/src/theory.md`'s "Units: two systems meeting at one
boundary" and "Insertion and deletion are not individually detailed-balanced" both describe a
real instance of exactly this). The ladder below is built around the particle number rather than
around energy for that reason.

**C0 — disabling exchange reproduces Milestone B exactly.** `run_gcmc!` at `exchange_prob=0`
against `run_nvt!`, same seed, RUBTAK 3×3×3 + CO2 with 5 and 3 initial guests in two systems:
`refpoints`, `orientations`, `Sk`, `energy`, `accepted` and `attempted` agree bit for bit, and both
drivers' own reported energy/energy-error agree bit for bit too (`gcmc_tests.jl`). This pins the
NVT-move machinery `run_gcmc!` shares with `run_nvt!` before any μVT-specific check runs.

**C1 — the ideal-gas limit against physical anchors, not the code's own inputs.** With guest–host
and guest–guest interactions switched off — a single ε=0 Lennard-Jones type, `tail_correction =
false`, zero guest charges, confirmed directly (every term `exchange_constant_term` adds is
exactly zero, and a 5000-attempt chain's running energy stays exactly `0.0` throughout, not merely
small) — 1500–3000 independent single-system replicas' final occupancy, treated as iid draws of
the stationary distribution, give a sample mean and variance matching `⟨N⟩ = fV/k_BT` and the
Poisson relation `\mathrm{Var}(N)=⟨N⟩` within 5 standard errors, at TWO state points computed as
literal, hand-transcribed numbers rather than by calling any of this package's own code
(`ideal_gas_tests.jl`'s own comment: a self-referential target would be blind to a uniform scale
error in `f`, exactly the class of bug a missing `PASCAL` factor is): Loschmidt's number (1 atm,
273.15 K, ⟨N⟩=1 in 37,219 ų) and kUPS's own `examples/mcmc_rigid.yaml` state point (1e4 Pa,
298.15 K, RUBTAK 3×3×3's 61,457 ų giving ⟨N⟩=0.1493, `k_BT=0.025693` eV, pinned as a literal
too). A worked, one-off demonstration (not a permanent test, to avoid a scratch bug living on in
`src/`) confirms this ladder rung has teeth: substituting `N` for `N+1` in
`log_insertion_prefactor` and rerunning the Loschmidt case with identical seeds shifts the sample
mean by an EXACT `+1.0` (a ~39σ effect) while leaving the variance bit-for-bit unchanged — an
algebraic consequence of evaluating the correct prefactor one guest count too low, not a vague
"gets worse".

**C2 — the fugacity path exercises the equation of state.** Every other exchange test in this
ladder runs at a pressure low enough that the fugacity coefficient `φ ≈ 1`, so a caller that
accidentally passed raw pressure instead of `peng_robinson_fugacity`'s `f` would pass unnoticed.
CO2 at 298 K and 5e6 Pa has `φ` well below 1 (Peng–Robinson, confirmed `< 0.8` before the chain
even runs), so the ideal (`PV/k_BT`) and real (`φPV/k_BT`) predictions for `⟨N⟩` differ by more
than 20% — a many-σ discriminator. The same ideal-gas replica machinery, real CO2 critical
constants, matches the REAL prediction within 5 standard errors and misses the ideal one by more
than 5 (`ideal_gas_tests.jl`).

**C3 — R2, the merged Henry's-law / detailed-balance test.** With interactions on, RUBTAK 3×3×3 +
CO2 at 500 Pa (confirmed inside the isotherm's Henry-linear regime by a separate two-pressure
check: `loading/pressure` at 200 and 500 Pa matches the `N→0` slope `widom`'s own Henry
coefficient predicts, within 5 combined standard errors), 64 replica chains run together with
Widom test-particle insertion along each chain (Milestone B's own trick, generalized to whatever
occupancy the chain currently holds). Every sample is binned by the chain's occupancy `N` at the
moment it was taken, giving, per `N`, both the visit-count ratio `P(N{+}1)/P(N)` and the
Widom-along-chain average `⟨\exp(-\Delta U_{\mathrm{ins}}/k_BT)⟩_N`
(`docs/src/theory.md`'s own R2 formula, `P(N{+}1)/P(N) = (fV/((N{+}1)k_BT))⟨\exp(-\Delta
U_{\mathrm{ins}}/k_BT)⟩_N`): every well-sampled loading agrees within 4 combined standard errors
(a pooled-ratio-plus-jackknife estimator throughout, avoiding the Jensen-inequality bias a
per-block ratio would carry), and the `N=0` value — expressed as a Henry coefficient — agrees with
Milestone A's `widom`, run independently on the pristine framework with its own RNG stream, within
5 combined standard errors. This one test ties Milestone C to Milestone B under the real
potential, with a closed-form target at every loading rather than only at `N=0`.

A companion test demonstrates C3's own discriminating power (mirroring how the Milestone B ladder
demonstrates the energy audit's): running the identical setup with the chain's OWN
insertion/deletion fugacity multiplied by 1.5, while the comparison's target fugacity stays the
true, unperturbed value, makes every well-sampled loading fail by more than 3σ, with the
recovered `\mathrm{LHS}/\mathrm{RHS}` ratio matching the injected 1.5× factor to within 0.15 — the
test does not merely pass on correct code, it fails in the expected, quantitative way on
incorrect code (`henry_detailed_balance_tests.jl`).

**Audit false-positive rate on CUDA.** The same `audit_energy!` tolerance Milestone B's own ladder
validates on the CPU was re-measured on CUDA specifically, where the device-resident chain state
is a genuinely separate allocation from the host's rather than an alias of it: 224 (Float64) and
256 (Float32) trials per checkpoint, at 1,000/5,000/20,000 accepted moves, RUBTAK 3×3×3 + CO2. A
missing device-to-host sync of the audit's own running-error accumulators gave false-positive
rates up to 39.1% at 1,000 moves (dropping toward 0% as more accumulated moves diluted the effect
of the stale, all-zero accumulator); after syncing them and scaling the audit's recompute-side
tolerance by the number of terms `total_energy` actually sums, the false-positive rate is 0.0% at
every checkpoint, both precisions
(`bench/results/pureadsorb_audit_tolerance_falsepositive_neuromancer4070_cuda_20260927_7f1032f.json`).

**C4 — kUPS GCMC cross-check.** kUPS's shipped `examples/mcmc_rigid.yaml`, run UNCHANGED: its own
comment mislabels a pressure of 1e4 Pa (0.1 bar) as "10 bar", and leaves
translation/rotation/reinsertion at 0 with `exchange_prob` unset (defaulting to 0.5, the only
nonzero weight, so every cycle is an exchange attempt) — task 9 matches both quirks literally
rather than correcting them, since correcting either stops being the same case. RUBTAK 3x3x3 +
CO2, 298.15 K, matched cutoffs/precision/seed/cycle counts:

| Quantity | PureAdsorb | kUPS | Combined SE | Deviation |
|---|---|---|---|---|
| Loading (guests) | 31.745 ± 1.002 | 31.216 ± 0.879 | 1.333 | 0.40 σ |
| Energy (eV) | −7.5963 ± 0.2617 | −7.4346 ± 0.2410 | 0.3558 | −0.45 σ |
| q_st (eV) | 0.26516 ± 0.00519 | 0.26036 ± 0.00298 | 0.00599 | 0.80 σ |

PureAdsorb's cycle is a fixed 20 move attempts; kUPS's `min_cycle_length` of 20 is a lower bound on
its cycle. Two conventions this comparison must get right: kUPS reports the FULL system energy including
`U_host-host`, subtracted here via a second kUPS run of the same host at zero guests (exactly
Milestone B's B2 issue); and kUPS's GCMC analyzer computes the OPPOSITE sign of its own Widom
analyzer for `q_st` (`cov(U,N)/var(N) - kT` vs. `kT - <dU*W>/<W>`), so its raw output is negated
before comparison, matching PureAdsorb's own Widom-convention `fluctuation_qst`. At this pressure
`phi=0.99949`, so the comparison does not exercise the equation-of-state path beyond a 0.05%
correction (C2, above, covers that). All three quantities agree within 1 combined standard error.

**kUPS's GCMC memory ceiling is 8 systems** on a 12 GiB RTX 4070 (`bench/run_kups_gcmc.sh
nscale`), worse than its 32-system NVT ceiling for a comparable case — bounding what a batched
throughput comparison could even attempt.

**Methane in IRMOF-1: compared with experiment, not with another code.** `read_cif` expands
RASPA2's own IRMOF-1 CIF (`data/raspa2_IRMOF-1.cif`, `F m -3 m`, #225, 192 listed operations) to
424 atoms (Zn32 O104 C192 H96, Z = 8 formula units of Zn4O(BDC)3) at a density of 0.593 g/cm3
(published ~0.59–0.61). The expansion reproduces `data/IRMOF-1_P1.cif`, produced from the same
file by a separate script (`bench/irmof1_expand_to_p1.jl`), atom for atom, and that file matches PorousMaterials.jl's independently published P1 IRMOF-1 within 3e-5 (checked once;
the GPL-licensed file is not committed). The file's charges are all zero, which is exact for
TraPPE-UA methane: the guest site carries zero charge (`data/ch4.yaml`), so no host charge enters
its energy.

A 10-point, 3-replica isotherm at 298.15 K on a 2×2×2 supercell (`bench/gpu/irmof1_ch4_isotherm.jl`,
UFF framework and TraPPE-UA methane from `data/trappe.yaml`) gives
**13.57 ± 0.05 mol/kg at 36 atm** (5,000 warmup and 20,000 production cycles of 20 move
attempts), 33% above the 10.17 mol/kg Eddaoudi et al. (Science 2002, 295,
469) measured. No published RASPA GCMC curve for literal IRMOF-1 was found to compare against (the
MOFX-DB "hMOF-6" curve is a fluorinated-linker derivative), so this is a check of plausibility, not
a code-to-code validation.

Every number above and its provenance is in `bench/results/README.md` and the JSON/test files it
cites.

## Binary gas mixtures against kUPS v1.1.0

kUPS v1.1.0 ships no mixture input, so the two binary cases are built from its own files. The
only values PureAdsorb chose are the gas composition (CO2/N2 15/85 and CO2/CH4 50/50), the total
pressure (1 bar) and the binary interaction parameters (`k_ij = 0`). Everything else is a kUPS
file used unchanged: `examples/adsorbate/{co2,n2,ch4}.yaml`, `examples/lennard_jones/trappe.yaml`
and `examples/host/RUBTAK.cif` (copied in `data/`), with the settings of the single-species GCMC
comparison above: RUBTAK 3×3×3, 298.15 K, 12 Å real-space and Ewald cutoffs, Ewald precision 1e-6,
kUPS's default move weights. kUPS runs 1000 warmup and 10,000 production cycles with
`min_cycle_length` 20; PureAdsorb runs fixed cycles of `cycle_length` 20 move attempts, at two
lengths (1000 warmup and 10,000 production cycles, and 10,000 warmup and 30,000 production cycles). The
kUPS inputs are `bench/kups_mixture_{co2_n2,co2_ch4}_rubtak.yaml`, run by
`bench/run_kups_mixture.sh`; PureAdsorb runs `bench/gpu/mixture_gcmc.jl` on the RTX 4070 in Float64
(PureAdsorb commit `deee2b5`, kUPS commit `7bbe7f7`). A comparison script,
`bench/mixture_vs_kups.jl`, writes `pureadsorb_mixture_vs_kups_*.json`.

PureAdsorb runs 8 independent chains of one seed-42 batch; the quoted value is the mean over chains
and its standard error is built from each chain's 10-block average. kUPS runs one chain per seed,
with its own block count (4 for most runs); the quoted value pools 5 (CO2/N2) or 4 (CO2/CH4)
independent seeds as the mean of the runs, with the standard error of each run from kUPS's
`analyze_mcmc_file`. kUPS reports the full system energy including the host-host term, so each
run's zero-guest baseline is subtracted. The heat of adsorption is not compared: kUPS's sign
convention is opposite to PureAdsorb's, and PureAdsorb does not report it for mixtures.

CO2/N2 15/85, 1 bar (fugacities 14,941 Pa and 84,965 Pa):

| Quantity | kUPS | PureAdsorb, 11,000 cycles | Deviation | PureAdsorb, 40,000 cycles | Deviation |
|---|---|---|---|---|---|
| CO2 loading (molecules) | 42.995 ± 0.441 | 41.260 ± 0.319 | −3.19 σ | 43.013 ± 0.343 | 0.03 σ |
| N2 loading (molecules) | 10.792 ± 0.114 | 10.830 ± 0.154 | 0.20 σ | 10.663 ± 0.098 | −0.86 σ |
| Energy (eV) | −11.881 ± 0.112 | −11.393 ± 0.084 | 3.48 σ | −11.858 ± 0.089 | 0.16 σ |

CO2/CH4 50/50, 1 bar (fugacities 49,750 Pa and 49,895 Pa):

| Quantity | kUPS | PureAdsorb, 11,000 cycles | Deviation | PureAdsorb, 40,000 cycles | Deviation |
|---|---|---|---|---|---|
| CO2 loading (molecules) | 97.215 ± 0.945 | 85.240 ± 1.301 | −7.45 σ | 94.431 ± 0.641 | −2.44 σ |
| CH4 loading (molecules) | 18.073 ± 0.268 | 19.064 ± 0.337 | 2.30 σ | 18.128 ± 0.233 | 0.15 σ |
| Energy (eV) | −27.393 ± 0.219 | −24.282 ± 0.323 | 7.97 σ | −26.639 ± 0.154 | 2.81 σ |

The 40,000-cycle runs (10,000 warmup, 800,000 move attempts per chain) agree with kUPS within 3 σ
in every quantity: within 0.9 σ for CO2/N2, and for CO2/CH4 within 0.2 σ for CH4 but with the CO2
loading 2.9% below kUPS's (−2.44 σ) and the energy 0.75 eV (2.8%) above (2.81 σ). The 11,000-cycle
runs (1000 warmup, 220,000 move attempts per chain) do not: the CO2/N2 CO2 loading and energy are
3.2 σ and 3.5 σ from kUPS's, and the CO2/CH4 CO2 loading and energy 7.5 σ and 8.0 σ. The loadings
and energies of the two lengths differ by more than their standard errors (CO2 in CO2/CH4: 85.24
against 94.43), so these quantities depend on the run length at 11,000 cycles. The kUPS standard
errors rest on four to nine blocks and are themselves uncertain.

**Henry regime.** At low pressure each species' mixture loading should equal its own Widom Henry
coefficient times its fugacity. `bench/gpu/mixture_henry.jl` runs `widom` on the same framework
for each species (five seeds of 2,000,000 insertions each) and a 16-chain mixture GCMC (1000
warmup and 60,000 production cycles) on CUDA. K_H is the mean of the five seeds, and its error is
the standard deviation between seeds divided by √5, not the block error of a single `widom` call:
for CO2 the five seeds give K_H = 6.411, 6.336, 6.277, 6.308 and 6.250 × 10⁸ Å³/eV, a seed-to-seed
standard deviation of 6.2 × 10⁶, while the block error of the first call is 3.1 × 10⁶. The
estimator's seed-to-seed spread is therefore about twice what one call's block error indicates.

| Case | Species | Fugacity (Pa) | Mixture loading | K_H × f | Deviation |
|---|---|---|---|---|---|
| CO2/N2 15/85, 500 Pa | CO2 | 75.0 | 0.2937 ± 0.0028 | 0.2957 ± 0.0013 | −0.63 σ |
| CO2/N2 15/85, 500 Pa | N2 | 425.0 | 0.08091 ± 0.00061 | 0.08101 ± 0.00005 | −0.17 σ |
| CO2/CH4 50/50, 100 Pa | CO2 | 50.0 | 0.1972 ± 0.0019 | 0.1971 ± 0.0009 | 0.02 σ |
| CO2/CH4 50/50, 100 Pa | CH4 | 50.0 | 0.04607 ± 0.00044 | 0.04601 ± 0.00005 | 0.15 σ |

(`pureadsorb_mixture_henry_*_20261217_1c0be81.json`.) All four species agree with K_H × f within
1 σ.

**Single-species CO2 control.** `bench/gpu/henry_co2_control.jl` runs the same comparison for CO2
alone (16 chains, 1000 warmup and 60,000 production cycles, K_H as the five-seed mean of
`widom` with 2,000,000 insertions per seed):

| Pressure (Pa) | Fugacity (Pa) | GCMC loading | K_H × f | Deviation |
|---|---|---|---|---|
| 50 | 50.0 | 0.1959 ± 0.0010 | 0.1971 ± 0.0009 | −0.93 σ |
| 500 | 500.0 | 1.945 ± 0.007 | 1.971 ± 0.009 | −2.39 σ |

(`pureadsorb_henry_co2_control_*_20261217_1c0be81.json`.) The loadings are 0.6% and 1.3% below
K_H × f; neither exceeds 3 σ. The seed-42 `widom` call alone gives K_H = 6.411 × 10⁸ Å³/eV, 1.5%
above the five-seed mean of 6.316 × 10⁸ Å³/eV (error 2.8 × 10⁶); with that single value the same
GCMC loadings would be 3.0 σ and 4.7 σ below K_H × f. The 500 Pa point is 2.4 σ low, and this measurement does not
show whether that is a fluctuation or a small real deficit.

**CPU and CUDA agree.** The same seed-99 CO2/N2 run (4 chains, 500 warmup and 2500 production
cycles) on the CPU and CUDA backends gives identical loadings (CO2 34.1406, N2 11.0303) and
energies that differ by 5e-15 eV
(`pureadsorb_mixture_co2_n2_*_{cpu,cuda}_float64_20261217_deee2b5_seed99.json`). The run is short;
the check is the equality of the backends, not the loadings' values. The energy audit
runs every 500 cycles in every run above and raised no failure.

**Ideal-gas limit on CUDA.** `test/mixture_moves_tests.jl` runs the independent-Poisson check for
two non-interacting species on the CPU and, tagged `:gpu`, on CUDA through the same function.
