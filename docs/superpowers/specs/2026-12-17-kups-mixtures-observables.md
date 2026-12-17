# kUPS v1.1.0 conventions: adsorbate mixtures and observables

Scope: what kUPS v1.1.0 (`~/src/kups-v1.1.0`) does for several adsorbate species, and which
observables it offers. This is the Task 0 deliverable of
`docs/superpowers/plans/2026-12-15-mixtures-and-analysis.md`. Every statement cites file:line in
the kUPS tree (paths relative to `src/kups/` unless prefixed `test/`, `ci/`, `examples/`). Things
read but not run are stated as such; "not verified" marks what the source alone does not settle.
Later mixture/analysis tasks must not assume a convention absent from this file.

## 1. Configuration

- `adsorbates:` is a tuple of `AdsorbateConfig` (`application/simulations/mcmc_rigid.py:192`).
  Species are identified by their position in that tuple (the `MotifId`), built by
  `Table.union` in `application/mcmc/data.py:449-452`.
- Per-species fields: `critical_temperature`, `critical_pressure`, `acentric_factor`,
  `positions`, `symbols`, `charges`, `masses`, `atomic_numbers` (`application/mcmc/data.py:61-79`).
  Example files: `examples/adsorbate/{co2,n2,ch4,h2o,ethene}.yaml`; `n2.yaml` is a 3-site model
  with a massless virtual site `M_n2` (atomic number 0).
- Per-host fields (`HostConfig`, `application/mcmc/data.py:175-199`):
  - `pressure`, `temperature`: total pressure of the reservoir.
  - `init_adsorbates: tuple[int,...]`, default `(0,)`: initial molecule count per species, indexed
    like `adsorbates`; the loop is `enumerate(host.init_adsorbates)` (`data.py:505-511`), so a
    shorter tuple silently starts the missing species at zero.
  - `adsorbate_composition: tuple[float,...]`, default `(1.0,)`: gas-phase mole fractions
    ("must sum to 1", `data.py:190-191`). No validator checks the sum or the length against
    `len(adsorbates)` (none in `HostConfig`; `data.py:458-466` passes the values straight to the
    EOS).
  - `adsorbate_interaction: tuple[tuple[float,...],...]`, default `((0.0,),)`: the binary
    interaction matrix `k_ij`, `n x n` (`data.py:192-193`). Symmetry is not enforced (not verified
    beyond the absence of a validator).
  - `blocking_spheres`: outer tuple per species (`data.py:196-199`).
- Lennard-Jones parameters are keyed by atom label, one table for hosts and all species
  (`mcmc_rigid.py:141-169`); a label missing for any species raises (`mcmc_rigid.py:161-163`).
  `examples/lennard_jones/trappe.yaml` has `N_n2`, `M_n2: [null, null]`, `C_co2`, `O_co2`, `CH4`
  (lines 211-215).
- **No binary-mixture GCMC input exists in kUPS v1.1.0.** `examples/mcmc_rigid.yaml` and
  `ci/statistical/inputs/*/gcmc_co2_rubtak.yaml` list one adsorbate. The only multi-species
  fixtures are unit-test constructions (`test/application/test_mcmc_rigid.py:564-596`, a
  CO2-like pair with `composition (0.5, 0.5)`, used for energy corrections, not a GCMC run) and
  `test/application/test_mcmc_data.py:73-86` (`_host(n_species=...)`, equal fractions, zero `k_ij`).
  A CO2/N2 RUBTAK run therefore needs a config written from `co2.yaml`, `n2.yaml`, `RUBTAK.cif` and
  `trappe.yaml`; it is not a shipped example.

## 2. Mixture fugacity

`mcmc/fugacity.py`; called from `application/mcmc/data.py:455-466`.

- Per-species reduced variables use each species' own critical constants: `P/Pc_i`, `T/Tc_i`
  (`fugacity.py:180-181`, kernel args `:44-50`).
- `m_i = 0.37464 + 1.54226 w_i - 0.26992 w_i^2` (no high-`w` branch) (`:85`);
  `sqrt_alpha_i = 1 + m_i (1 - sqrt(Tr_i))` (`:86`);
  `A_i = 0.45724 Pr_i / Tr_i^2 sqrt_alpha_i^2`, `B_i = 0.0778 Pr_i / Tr_i` (`:88-89`).
- Mixing (van der Waals one-fluid): `A_ij = (1 - k_ij) sqrt(A_i A_j)` (`:91`),
  `B_mix = sum_i y_i B_i` (`:92`), `A_mix = sum_ij y_i y_j A_ij` (`:93`).
- Cubic in `Z`: coefficients `[1, B-1, A - 3B^2 - 2B, -(AB - B^2 - B^3)]` (`:95-102`).
- Root filter: `|Im| < eps^(1/2)` and `Z > B_mix + eps^(3/4)` (`:110-112`). Among valid roots, the
  one with the lowest `ln phi_i` is taken, **per species** via `argmin(..., axis=1)`
  (`:129-134`; follows RASPA2 `equations_of_state.c`, comment `:130`). Different species can
  therefore select different roots in principle; the returned `Z` is also per species
  (`safe_Z[solution_idx]`, shape `(n,)`, `:134`).
- `ln phi_i = (B_i/B_mix)(Z-1) - ln(Z-B_mix) - A_mix/(2 sqrt2 B_mix) *
  (2 sum_j A_ij y_j / A_mix - B_i/B_mix) * ln((Z+(1+sqrt2)B_mix)/(Z+(1-sqrt2)B_mix))` (`:120-128`).
- Log fugacity of species `i`: `ln f_i = ln P + ln phi_i + ln y_i` (`:186-192`), reference pascal.
  A species with `y_i = 0` gives `-inf` (not verified further).
- The system stores `log_fugacity` of shape `(n_systems, n_species)` (`data.py:328`) and the
  activity `f/kT` in log form (`data.py:343-356`); `k_B` is `units.constants.k_B`
  (`data.py:350`).
- The pure-component and mixture checks in `test/mcmc/test_fugacity.py` (reduction to a single
  species around `:127-185`, CO2/CH4 against numpy `:194-223`) are usable as reference values.
  Read only, not run.

## 3. Moves for mixtures

Weights: `translation_prob`, `rotation_prob`, `reinsertion_prob` (default 1/6 each) and
`exchange_prob` (default 1/2), normalized, chosen with `jax.random.choice` over
`propose_mixed` (`application/mcmc/data.py:214-218`; `core/propagator.py:257-262`;
`mcmc/moves.py:1125-1134,1188-1304`).

- **There is no identity-swap move.** The GCMC propagator has translation, rotation, reinsertion
  and exchange only (`moves.py:1188-1304`). An exchange is either an insertion or a deletion.
- Exchange: a fair coin `randint(0,2)` picks insert or delete (`moves.py:1273-1292`).
- **Insertion**: species chosen uniformly, `jax.random.choice(arange(n_motifs))`, `1/n_species`,
  independent of composition and counts (`moves.py:620-623`). Position: uniform in fractional
  coordinates (`:632-633`); orientation: uniform random quaternion (`:634`); then wrapped (`:639`).
  Template atoms come from the species' motif rows (`:624-630`).
- **Deletion**: species chosen uniformly the same way (`moves.py:716`); then a uniformly random
  molecule of that species in the system (`:717-728`, `random_select_groups` `:122-150`).
- A deletion whose chosen species has no molecule selects nothing. By reading `ExchangeChanges.is_noop`
  (`moves.py:541-554`) and the propagator's `is_noop` hook (`:1304`), such a move appears to skip
  the energy evaluation and leave the state unchanged. Inferred from the source, not run; whether
  it counts toward the acceptance-rate tracker is not verified.
- Acceptance (`mcmc/probability.py:126-188`): per system
  `ln r = sum_i (N_i' - N_i) ln(f_i V / kT) + ln(N_i! / N_i'!)` plus the Boltzmann term
  (`-beta dU`, `:57-120`, `:192-242`). With `N_i` the per-species count read by `motif_counts`
  (`:245-262`), an insertion of species `s` contributes `ln(f_s V / (kT (N_s + 1)))`, a deletion
  `ln(N_s kT / (f_s V))` (`:182-186`). The proposal factors `1/n_species` and `1/N_s` cancel
  against the reverse move except through this `N_s` term, which is why the move's own log ratio is
  zero (`moves.py:809-862`, docstrings). Fugacity is not divided by `kT` twice: the activity is
  `f/kT` and is multiplied by `V` (`probability.py:154-157,182`).
- Cycle length: `max(max over systems of total molecule count, min_cycle_length)`, total over all
  species (`application/simulations/mcmc_rigid.py:469-474`).
- Buffer sizing for mixtures: free volume over the smallest motif's occupied volume, capped by
  `max_enhancement=1e4` times the ideal-gas count at the **largest** species activity
  (`data.py:537-579`, activity max at `:574`). Capacity checks are runtime assertions
  (`moves.py:643-656`).
- Energy terms are species-agnostic: LJ, LJ tail correction, Ewald (with an exclusion mask for
  intramolecular pairs) and optional blocking spheres, built once for all particles
  (`mcmc_rigid.py:371-398`). Tail correction and Ewald net-charge/self terms are rigid-body
  compositions (`make_rigid_body_composition`, `mcmc_rigid.py:376-381`).
- Widom with several species is **not per species**. The probe reuses `ExchangeMove.propose_insertion`
  (`application/simulations/mcmc_widom.py:283-296`), which draws a random species each test
  (`moves.py:620-623`), and `WidomStatistics` has one accumulator per system
  (`mcmc/widom.py:103-117`). A multi-species Widom run returns an average over species, not a
  per-species `K_H`. Per-species `K_H` needs one single-species kUPS Widom run per species.

## 4. Outputs and analysis per species

Logged every cycle (`application/mcmc/logging.py:206-246`): per-`(system, motif)` molecule counts
(`particle_count`, `:207,241`), total potential energy and its LJ/Ewald parts (`:215-222`), step
widths and acceptance rates (`:223-238`), optional guest stress (`:209-213`).

`analyze_mcmc` (`application/mcmc/analysis.py:99-185,189-237`), one result per system:

- `loading`: block average of the per-species counts, shape `(n_species,)` (`:132`). Plain counts,
  no normalization by cell volume or mass.
- `energy`: block average of the total potential energy (`:125-130`).
- `heat_of_adsorption`, per species (`:134-144`). Per block: covariances `C_ij = <N_i N_j> -
  <N_i><N_j>` and `d_i = <U N_i> - <U><N_i>`, then `hoa_j = sum_i d_i (C^-1)_ij - kT`, then
  `block_average_from_blocks`. This is `cov/var - kT` for one species (**opposite sign to
  PureAdsorb's `kT - cov/var`**, `src/gcmc.jl:51-56`), and a per-block ratio (PureAdsorb pools
  moments and jackknifes, `src/gcmc.jl:58-64`). `jnp.linalg.inv` has no guard against a singular
  covariance (a species whose count never changes in a block, e.g. an empty species); not verified
  what the result is then.
- `total_heat_of_adsorption`: per-block weights `N_blocks / sum(N_blocks)`, weighted sum of the
  per-species values, then block-averaged (`:146-148`).
- `n_blocks`: when `None`, it is chosen from the **energy** series by `optimal_block_average`
  (`:125-128`) and reused for the loading, `<UN>`, `<NN>` and the stress averages (`:130-184`).
  The loading is not given its own optimal block count.
- Pressure/stress components when the stress logger is on (`:150-184`).

`optimal_block_average` (`core/utils/block_average.py:242-305`): block counts form a geometric
series from `n_samples // 2` down to `min_blocks=4` (`:222-232`); SEMs are computed for each
(`:234`); the first consecutive pair whose relative SEM change is below `rtol=0.05` selects the
block size of the **second** of the pair (`:292-296`); with no plateau, the largest block size
(fewest blocks) is used (`:297-299`). `optimal_n_blocks = n_samples // block_size` (`:303`).
Trailing samples that do not fill a block are dropped (`:41-88`). SEM is
`std(block_means, ddof=1) / sqrt(n_blocks)` (`:116`). For multidimensional input the maximum
relative change across elements decides (`:288-290`). The relative change adds a floor of
`finfo.tiny` for quantities and `1e-10` for plain arrays (`:285-286`).

Widom analysis (`analysis.py:318-385`): `mu_ex = -kT ln<W>`, `K_H = V <W>/kT`,
`q_st = kT - <dU W>/<W>`, computed from block means of per-cycle `<W>` and `<dU W>`
(`:364-373`); the block count comes from the `<W>` series (`:342-346`).

## 5. Observables and Hessians

- `observables/` contains only `pressure.py` (ideal-gas pressure), `stress.py` (virial stress,
  atomic and molecular) and `radial_distribution_function.py`.
- RDF (`observables/radial_distribution_function.py:90-146`): one `g(r)` per system over **all**
  particles, with no per-species or host/guest selection (positions table is used as given,
  `:129-135`); pair exclusion is only the self pair (`exclusion = arange`, `:82-83`). Bins are
  `ceil(d/dr)` with `dr = rmax/bins` (`:133-134`); centers `(i+0.5) dr` (`:142`); normalization
  `4 pi dr rho N (r^2 + dr^2/12)` with `rho = N/V` and `N` the particle count of the system
  (`:143-146`). Whether the neighbor list returns each pair once or in both orders is not settled
  by the source read here: the unit test uses a mock list (`test/observables/test_radial_distribution_function.py:67-86`)
  and the docstring formula sums over `i != j` (`:20`). This must be checked before a
  PureAdsorb RDF is compared numerically.
- RDF is **not** wired into the MCMC application (no import under `application/`, logging has no
  RDF field, `logging.py:206-246`). Offline use: `offline_radial_distribution_function(positions,
  cell, rmax, bins, batch_size)` (`:200-280`) on a position array, one `g(r)` per frame.
  Comparing against kUPS therefore means feeding the same frames to this function; the HDF5 file
  stores adsorbate particles per cycle and the host once (`logging.py:199-205,241`).
- Hessians: `PotentialOut` has Gradients/Hessians slots (`core/potential.py:83`), but the MC path
  sets both to `EmptyType` (`mcmc_rigid.py:233-237,371-398`) and
  `make_boltzmann_probability_ratio` states the cache is energy-only (`mcmc/probability.py:323-324`).
  The rigid MC and Widom paths do not use Hessians (the only gradient use is the stress logger,
  `mcmc_rigid.py:603-664`).

## 6. PureAdsorb status per kUPS feature

Read from `src/` (`fugacity.jl`, `forcefield.jl:76-83`, `state.jl`, `gcmc.jl`, `moves.jl`,
`batch.jl`, `widom.jl`, `isotherm.jl`).

| kUPS feature | PureAdsorb | Missing |
|---|---|---|
| Species list | One `Guest{T,N}` (static `N` sites), passed through `FrameworkBatch`, `SystemState`, kernels, `compact_guest` (`forcefield.jl:76`, `moves.jl:257`, `batch.jl:56-60,288-317`, `gcmc.jl:162,188-190`) | A species table (per-species sites, types, charges, site count); kernels are specialized on `N` |
| PR fugacity | Pure component only: `peng_robinson_fugacity(P,T,tc,pc,omega)` (`fugacity.jl:82`), same cubic, root filter, lowest-`ln phi` selection as kUPS | Mole fractions, `k_ij`, `A_mix`/`B_mix`, per-species `ln phi_i` and `ln y_i`; `fugacity` in `run_gcmc!` is one number per system (`gcmc.jl:180,182`) |
| `init_adsorbates` / composition / `k_ij` config | Not present | Config fields and validation (kUPS has none for sum or length) |
| Per-species occupancy and capacity | Scalar `occupancy[n]`, one capacity per system (`state.jl:89-105,132-146`) | Per-species counts and per-species slot identity (`SystemState` stores poses only; a slot has no species) |
| Insertion/deletion | `mc_exchange!` fair coin, uniform random guest of the single species; prefactor `log(fV) - log(N+1) - log(kT)` (`moves.jl:215-240,1295-1307`) | Species draw (`1/n_species`), per-species `N_s` in the prefactor and in guest selection, per-species fugacity |
| Pose-independent exchange terms | Affine in total `N` for one species: tail correction, net-charge, self/exclusion (`moves.jl:728-800`, `exchange_constant_coeffs`) | Terms depend on all species' counts (tail correction and net charge are quadratic in the count vector); `p + q N` no longer suffices |
| Guest-guest energy, structure factor | Single guest type in the pair loops and in `Sk` updates (`moves.jl:691-725`, `guest.jl`) | Cross-species pair types and charges |
| Identity swap | Not present | Not present in kUPS either; nothing to port |
| Mixed-system energy audit | `audit_energy!(batch,state,guest,ff,n,nmoves)` (`audit.jl:97`, one guest) | Per-species recompute |
| GCMC outputs | `GCMCResult`: loading, energy, one `q_st`, `corr_UN` (`gcmc.jl:32-43`) | Per-species loading and `q_st`, covariance-matrix `q_st`, total `q_st` |
| Block averaging | Fixed `nblocks=10`, remainder folded into the last block (`nvt.jl:121-140`) | `optimal_block_average` (4+ blocks, 5% plateau rule, dropped remainder) |
| Widom | One `Guest` per call (`widom.jl:256-299`); per-species `K_H` is just one call per species | Nothing for the per-species case; kUPS has no multi-species Widom to compare against |
| RDF, Hessian | Absent | RDF per section 5; Hessian not used by kUPS MC |

## 7. Conflicts with the plan

1. Mixtures 4 ("Henry regime reproduces each species' Widom K_H ... agrees with kUPS"): kUPS has
   no per-species Widom (section 3). The kUPS reference for each species' `K_H` is a separate
   single-species kUPS Widom run. A multi-species kUPS Widom would average species.
2. Mixtures 4 ("CO2/N2 in RUBTAK, kUPS's example inputs"): no binary example is shipped
   (section 1). The inputs must be authored from the shipped CO2, N2, RUBTAK and TraPPE files and
   recorded in the repo as the validation input.
3. Mixtures 3 ("identity swap if kUPS has it"): kUPS does not (section 3). Drop it.
4. Analysis 1: kUPS's heat of adsorption differs from PureAdsorb's in sign convention and in
   estimator (per-block covariance-matrix inverse, then block mean, versus pooled moments with a
   jackknife). `gcmc.jl:51-56` cites the older commit's line numbers (`analysis.py:122-126`,
   `:326-332`); in v1.1.0 they are `:139-144` and `:370-373`. "Match kUPS's definitions" needs a
   decision between the two sign conventions and estimators. Also kUPS uses one block count (from
   the energy series) for loading and heat of adsorption.
5. Analysis 3: Hessians are not used by kUPS's MC path (section 5). Defer, as the plan allows.
6. Analysis 2: kUPS's RDF is an offline, all-particle function, not logged by the MC app, and
   its pair-counting convention needs one more check (section 5). "Validated against kUPS on the
   same trajectory" requires exporting frames from a kUPS HDF5 run (kUPS runs are allowed only as
   an external reference).
7. Mixtures 1 ("published/hand-computed binary case"): kUPS's own test file already has binary
   and pure-limit checks (`test/mcmc/test_fugacity.py`); reuse its cases as reference values.
