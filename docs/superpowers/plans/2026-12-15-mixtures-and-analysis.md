# PureAdsorb.jl: gas mixtures and analysis (next round)

Goal: close the two kUPS v1.1.0 Monte Carlo gaps that matter for carbon-capture screening,
validated against kUPS v1.1.0 and benchmarked on the RTX 4070. MACE/ML potentials are out of
scope here (separate PureAtomistic agent).

## Token discipline

- Opus for design decisions and interpreting results; Sonnet agents for implementation,
  test runs and GPU benchmarks. Brief each agent with this file plus the task, not the chat.
- Filtered test items while iterating; full suite (208+ items) only before merge.
- GPU timing: 1 run per point; compare against an earlier run where the point repeats and
  flag >2% differences.
- Before any GPU run: `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`
  must list nothing else. Stop Ollama (`sudo systemctl stop ollama`); hiding CUDA from it
  does not keep it off the 4070.

## Carry-over (do first, small)

1. Rewrite `docs/src/benchmarks.md` around the verified kUPS v1.1.0 results: ~26x at
   kUPS's best setting (8 frameworks, single cycle; 10,271 vs 263,677 insertions/s), with the
   other setups (34x, 87x, 123x) and the caveats. Raw data:
   `~/src/PureAdsorb.jl-kups110/bench/results/verify_20261215/` and the
   `*_20261215*` JSONs there. Update `docs/src/index.md`/`validation.md` kUPS commit pins
   (e183c9a -> v1.1.0 where re-measured; keep e183c9a where not).
2. Commit the result files on branch `kups-v1.1.0-bench`, run the full suite, merge to master.
3. Open questions from verification: PureAdsorb vs kUPS mu_ex/K_H differ by 2.4 sigma at
   seed 42 (seeds 1-5 bracket kUPS more closely); check both codes' Boltzmann constant and
   run 3+ kUPS seeds before quoting physics agreement tighter than "within ~2.4 sigma".

## Task 0: read kUPS first (no code)

Read, in `~/src/kups-v1.1.0`, how kUPS handles several adsorbate species: the config
(`adsorbates:` list, per-host `init_adsorbates`), the mixture fugacity (Peng-Robinson mixing
rules and binary interaction parameters, if any), which moves exist for mixtures (per-species
insert/delete, identity swap?), how species are chosen per move, and what the analysis reports
per species. Also list kUPS's observables (RDF, others) and Hessian support. Output: a short
spec in `docs/superpowers/specs/` stating kUPS's conventions to reproduce, with file:line
references. Nothing in later tasks may assume a convention this task did not read.

## Mixtures

1. Mixture fugacity: multi-component Peng-Robinson matching kUPS's mixing rules; test against
   pure-component limit and a published/hand-computed binary case.
2. State and batch: per-species occupancy and capacity in `SystemState`; guests of several
   rigid species in one batch.
3. Moves: per-species insertion/deletion (kUPS has no identity swap, so neither does PureAdsorb), keeping detailed
   balance; extend the energy audit to mixed systems.
4. Gates: ideal-gas limit per species; Henry regime reproduces each species' Widom K_H;
   a binary GCMC run agrees with kUPS v1.1.0
   per-species loading and energy within combined standard errors. kUPS ships no mixture input; the case is CO2/N2 15/85 in RUBTAK built only from kUPS's own `examples/adsorbate/{co2,n2}.yaml`, `examples/lennard_jones/trappe.yaml` and `examples/host/RUBTAK.cif`, with k_ij = 0 and one pressure near 1 bar. A second binary, CO2/CH4 50/50 in RUBTAK at the same pressure, is built the same way from `examples/adsorbate/ch4.yaml`. The docs name the compositions, pressure and k_ij as the only values PureAdsorb chose.
5. Benchmark: binary GCMC throughput vs kUPS v1.1.0 at 1 and 8 frameworks.

## Analysis

1. Match kUPS's block averaging (`optimal_block_average`) definitions where PureAdsorb's differ;
   document any intentional difference.
2. Observables kUPS offers that apply to rigid MC (RDF first), each validated against kUPS on
   the same trajectory/inputs.
3. Hessian only if Task 0 shows it is used by kUPS's MC path; otherwise defer.

## Done means

Each feature: tests in the suite, a validation table against kUPS v1.1.0 in
`docs/src/validation.md`, a throughput row in `docs/src/benchmarks.md`, merged to master, CI green.
