# Benchmarks

PureAdsorb against [kUPS](https://github.com/cusp-ai-oss/kups) on the same GPU, followed by
PureAdsorb on other hardware. Numbers below are computed from the committed JSON and TSV files
in `bench/results/`; nothing here is re-measured for this page.

## Widom insertion rate vs kUPS v1.1.0, RTX 4070 12 GB

RUBTAK 3×3×3 + CO2, LJ 12 Å / Ewald 12 Å cutoffs, Ewald precision 1e-6, Float64, run on the
same card (host `neuromancer4070`, a USB4 eGPU enclosure) with the same host CIF, force field
and guest files. PureAdsorb reads the files copied from kUPS commit `e183c9a`; kUPS v1.1.0 rewrote them with explicit units, and every numerical value is unchanged (all 215 force-field entries compared; `RUBTAK.cif` is identical). kUPS is v1.1.0 (commit `7bbe7f7`, JAX
0.10.0); PureAdsorb is commit `e85ca1e`.

At kUPS's fastest setting on this card (8 frameworks, one cycle, which is also the largest
batch it ran here), PureAdsorb's Float64 marginal rate is about 26× kUPS's: 263,677 vs 10,271
insertions/s. Across the four setups measured the ratio is 26× to 123×:

| Setup | kUPS v1.1.0 (insertions/s) | PureAdsorb (insertions/s) | Ratio |
|---|---|---|---|
| 8 frameworks, single cycle | 10,271 | 263,677 | 26× |
| 8 frameworks, kUPS example shape | 7,799 | 267,432 | 34× |
| 1 framework, single cycle | 3,019 | 261,769 | 87× |
| 1 framework, kUPS example shape | 2,058 | 253,293 | 123× |

"Single cycle" runs all insertions as one kUPS cycle (`num_cycles = 1`), which is kUPS's
fastest layout for this workload and is the 26× headline. "kUPS example shape" uses 10
insertions per system per cycle with many cycles, like kUPS's own example configuration, but
with `num_displacements_per_cycle = 0`; kUPS's example uses 20 displacements per cycle, so these
runs omit that work and do not reproduce the example's full cost. The single-cycle and
example-shape rows use different total-insertion grids (see Caveats).

Rate is 1/slope of an ordinary least squares fit of median time against total insertions over
three points (see Method). kUPS times are whole-process wall time; PureAdsorb times are warm
in-process samples. The raw kUPS times are in
`bench/results/verify_20261215/results.tsv`; PureAdsorb's are the
`pureadsorb_widom_headtohead_*_20261215_e85ca1e.json` files.

### Caveats

- Replicates differ by point. The first kUPS run (1 framework, `nsys = 1` and `4`, single
  cycle; `kups_widom_timing_neuromancer4070_f64_20261215.json`) used 5 repetitions per point.
  The verification runs used 3 repetitions per kUPS point, except 1 at the 10^6-insertion point
  of the same-day A/B comparison (both versions), and 1 repetition per PureAdsorb point. Where a point was measured twice,
  the two agree within 2%. The 5-repetition fit for 1 framework gives 3,018 insertions/s,
  against 3,019 from the 3-repetition verification run.
- The example-shape rows contain no displacement moves (see above).
- On the 1-framework single-cycle case, kUPS v1.1.0 is about 16% slower than kUPS at commit
  `e183c9a`, measured alternately on the same day: 3,019 vs 3,579 insertions/s. The cause was
  not investigated. The September run of `e183c9a` gave 3,589 insertions/s.
- 8 frameworks is the largest batch run against v1.1.0 here. The 8-system memory ceiling
  quoted in the Memory section was measured against `e183c9a`; a 16-system run against v1.1.0
  was not made.
- PureAdsorb's rate barely depends on the batch size (261,769 at 1 framework and 263,677 at 8
  in the single-cycle setup), so the 1-framework ratios mostly reflect kUPS's lower rate at
  small batch sizes.

### Earlier measurement, kUPS `e183c9a`

The same comparison with kUPS at commit `e183c9a` and PureAdsorb at `b26cb8a` (September
2026, same card), single cycle:

| Code | Precision | Frameworks | Marginal rate (insertions/s) | Ratio to kUPS `e183c9a` |
|---|---|---|---|---|
| kUPS `e183c9a` | Float64 | 1 | 3,589 | 1.0× |
| kUPS `e183c9a` | Float64 | 8 | 10,942 | — (its best batch on this card) |
| PureAdsorb | Float64 | 1 | 263,818 | 73.5× |
| PureAdsorb | Float64 | 8 | 263,169 | 24.1× |
| PureAdsorb | Float64 | 64 | 263,806 | 24.1× (vs. kUPS's 8-fw row) |
| PureAdsorb | Float32 | 1 | 3,812,315 | 1,062.2× (reference; kUPS has no Float32 mode) |
| PureAdsorb | Float32 | 64 | 3,799,434 | 1,058.6× (reference) |

kUPS forces `jax_enable_x64` and has no Float32 mode for this workload, so the Float32 rows
have no kUPS counterpart; they are compared against kUPS's Float64 rate at 1 framework for
reference only. The figure below plots the kUPS v1.1.0 comparison above, not this earlier table.

![Widom marginal insertion rate, Float64, single cycle: kUPS v1.1.0 and PureAdsorb e85ca1e](assets/widom_vs_kups.png)

## Widom insertion rate, other hardware

The same case and source revision (`src/` is unchanged across the commits below, verified by
`git diff --stat <commit> b26cb8a -- src/`), on other cards. kUPS is not measured on any of
these, so the ratio column crosses machines and is not a like-for-like comparison of the two
codes.

| Code | Precision | Frameworks | Marginal rate (insertions/s) | Ratio to kUPS `e183c9a` (RTX 4070, 1 fw) |
|---|---|---|---|---|
| PureAdsorb (R9700, ROCm) | Float64 | 1 | 270,794 | 75.4× |
| PureAdsorb (R9700, ROCm) | Float64 | 64 | 269,620 | 75.1× |
| PureAdsorb (R9700, ROCm) | Float32 | 1 | 2,700,433 | 752.4× |
| PureAdsorb (R9700, ROCm) | Float32 | 64 | 3,708,049 | 1,033.1× |
| PureAdsorb (Apple M6, Metal) | Float32 | 1 | 2,118,441 | 590.2× |
| PureAdsorb (Apple M6, Metal) | Float32 | 64 | 2,112,754 | 588.6× |
| PureAdsorb (Apple M6, CPU) | Float64 | 1 | 243,011 | 67.7× |

Apple GPUs have no double precision, so there is no Metal Float64 row; the CPU row on the same
machine is its Float64 reference instead. Comparing PureAdsorb against itself at 1 framework,
same code: the R9700 is 1.0× the RTX 4070 in Float64 and 0.7× in Float32; the Apple M6's Metal
backend is 0.6× the RTX 4070 in Float32.

## NVT (canonical Monte Carlo) throughput, RTX 4070 12 GB

RUBTAK 3×3×3 + 50 CO2, `mc_step!` (one Metropolis translation attempt per chain per kernel
launch, the workgroup-per-chain kernel run at its default `groupsize = 64` — the minimax choice
over the groupsize sweep in `pureadsorb_groupsizesweep_neuromancer4070_cuda_{f64,f32}_20260927_b6cc175.json`,
detailed in `bench/results/README.md`) against kUPS's own `examples/nvt_co2_pressure_test.yaml`
case (the same 50-CO2 system) on the same card.

| Precision | Chains | Cost per move (µs) | Ratio to kUPS (387.6 µs/move) |
|---|---|---|---|
| Float64 | 1     | 187.2 | 2.1× |
| Float64 | 64    | 18.2  | 21.3× |
| Float64 | 256   | 15.8  | 24.6× |
| Float64 | 1,024 | 10.8  | 36.0× |
| Float32 | 1     | 177.7 | 2.2× |
| Float32 | 64    | 3.55  | 109.0× |
| Float32 | 256   | 1.98  | 195.5× |
| Float32 | 1,024 | 1.39  | 278.7× |

PureAdsorb's numbers are `per_move_s` from `pureadsorb_mcstep_neuromancer4070_cuda_f64_20260927_5ff7620.json`
and the `f32` file alongside it. kUPS's reference rate is the same OLS fit as the Widom
comparison above (`t = intercept + nmoves/rate`) over its own single-system timing sweep
(`kups_nvt_timing_neuromancer4070_f64_20260927.json`: nmoves = 100,000 / 500,000 / 1,000,000;
fitted intercept 24.3 s, rate 2,580 moves/s, i.e. 387.6 µs/move, residuals under 1% at every
point). **Batching does not raise kUPS's rate: 387.6 µs/move is its peak on this card at any
chain count.** Its own chain-count sweep
(`kups_nvt_nscale_neuromancer4070_f64_20260927.json`) gives an aggregate throughput, once the
24.3 s startup is subtracted, of about 1,880 moves/s at its largest working batch (32
systems) — lower than the single-system rate — and 64 systems fails outright during state
construction with `RESOURCE_EXHAUSTED` trying to allocate 10.49 GiB. So the single-system
figure is kUPS's best case on this card at any batch size, and every ratio above is measured
against that ceiling, not against a smaller number a larger kUPS batch might have reached.

![NVT cost per move: PureAdsorb vs kUPS](assets/nvt_vs_kups.png)

## Method

Both codes run on the same RTX 4070 (host `neuromancer4070`), but kUPS times its whole process
(interpreter startup, JIT compilation, and the insertions) while PureAdsorb's samples are
`Chairmarks` measurements of `widom(...)` warm, in-process — so `ninsert / t` is not comparable
between them directly. Instead, for each `nsys`, `t = intercept + ninsert / rate` is fit by
ordinary least squares over the median time at each `ninsert`, and the fitted `rate` is
compared; the intercept absorbs kUPS's per-process startup cost, which PureAdsorb's warm
in-process timing never pays. The v1.1.0 comparison above runs the two codes in separate blocks on the same day. The `e183c9a` comparison is an interleaved run on this
machine (kUPS at commit `e183c9a`, PureAdsorb at commit `b26cb8a`), alternating a kUPS block
with a PureAdsorb block at each `(nsys, ninsert)` point so neither code is measured entirely
cold or entirely GPU-warmed relative to the other. The other-hardware numbers use the same fit
and the same grid, run separately rather than interleaved (PureAdsorb commits `e903fac` for the
R9700 and `53f8e40`/`97efb80` for the Apple M6).

The three-point grid (`ninsert` = 10^4, 10^5, 10^6) spans two decades, which gives the largest
point most of an unweighted fit's leverage: the fitted rate describes the large-run limit, not
a reliable small-run estimate, and the intercept is not a reliable estimate of small-run
overhead. Residuals of the fitted line against the median times, RTX 4070, nsys=1: PureAdsorb
Float64 is +34.7% at `ninsert=10^4`, -12.7% at `10^5`, +0.11% at `10^6`; PureAdsorb Float32 is
+21.6%, -8.1%, +0.08% at the same three points. kUPS's residuals stay under 2.5% everywhere
(largest magnitude 2.4%, at `ninsert=10^4`), since its own ~17-20 s fixed cost dominates the
small end and its per-insertion rate dominates the large end evenly.

### Transfer is not the bottleneck

The RTX 4070 sits behind a USB4 (not PCIe-native) eGPU enclosure (an ASMedia ASM2464-class
bridge negotiating 40 Gb/s), so its host-device link runs PCIe gen 4 at 4 lanes under sustained
load rather than the card's native 16-lane slot; measured host-device bandwidth at the transfer
sizes `widom`'s own per-chunk copies use is 1.3-1.6 GB/s. Against the kernel-only phase0+phase1
time at `nsys=1` (242.4 ms Float64, 12.45 ms Float32, both medians from the committed
`kernel_only_s` samples), the per-chunk transfer is **0.55% of kernel time at Float64 and 6.1%
at Float32 — not the bottleneck at either precision on this card.**

Scaling the `ninsert=10^6` end-to-end median down to one chunk-equivalent and subtracting the
kernel-only time gives a total non-kernel overhead per chunk of 3.2% (Float64) and 29.0%
(Float32) of end-to-end time. Only a small part of that is the measured transfer time above;
the remainder — host-side pose generation, survivor compaction, and Boltzmann-weight
accumulation — has not been decomposed further. That 29% at Float32 is unmeasured, not
attributed to any one of those candidates.

## Fixed cost per process

| Code | Fixed cost per process (s) | What it includes |
|---|---|---|
| kUPS `e183c9a` | 17.2-20.5 (regression intercept of the September run) | interpreter startup, JIT compilation |
| PureAdsorb (CUDA) | 16.18 (median of 3 whole-process runs) | Julia startup, package load, kernel compilation, one warm sample |

PureAdsorb's fixed cost is `bench/results/pureadsorb_widom_processcost_neuromancer4070_f64_20260926.json`,
measured as whole-process wall time around a single-sample run, the same way kUPS's cost is a
whole-process time. The two costs are close on this card: process startup is not a large
advantage for either code here.

## Memory

kUPS batches insertions across all `nsys` systems into one compiled step, so its memory
requirement grows with `nsys` and is set by the batched-state size, not the card. On this 12 GB
card it builds `nsys ∈ {1, 2, 4, 8}` but fails at `nsys=16` with `RESOURCE_EXHAUSTED` trying to
allocate 10.08 GiB — the identical allocation size that failed on a 6 GB card at the same
`nsys=16`; doubling the card's memory (6 GB to 12 GB) bought exactly one more doubling of usable
batch size (4 to 8), not an unbounded increase, because the batched-state allocation itself
doubles with `nsys`. JAX also reserves most of the GPU's memory at process start by default,
independent of this allocation. PureAdsorb runs `nsys = 64` on the same card without difficulty.

PureAdsorb's own per-framework device footprint (RUBTAK 3×3×3 + CO2, default `cellwidth = 2`) is
143,436 B (Float64) and 89,552 B (Float32), from `bytes` in
`bench/results/pureadsorb_widom_scaling_galen_rocm_f64_run256_20260920_a4c86a7.json` and the
`f32` file alongside it.

## GCMC (grand canonical) exchange moves, RTX 4070 12 GB

`mc_insert!`/`mc_delete!` are the μVT exchange moves task 5's driver mixes 50/50 into a GCMC
chain (`bench/results/README.md`'s "μVT exchange moves: workgroup fan-out" section has the
kernel-level detail). kUPS runs its own exchange moves through the same `mcmc_rigid.py` chain
its NVT case uses, but has no dedicated single-move GCMC timing sweep of its own — only the
memory-ceiling sweep below and one accuracy validation run (`docs/src/validation.md`'s C4). This
comparison therefore reuses kUPS's own NVT peak rate, 387.6 µs/move (the NVT section above), as
the best available kUPS reference for the cost of one Metropolis attempt on this card: kUPS's
batching never beats its own single-system rate, so that one number is its ceiling for any move
type on this card, not only translation.

**One number here needs a caveat before the table.** `bench/gpu/exchange_bench.jl`'s own
committed numbers (`pureadsorb_exchange_percall_*.json`) are not cited below: that script issues
`mc_exchange!` from top-level script variables and, in its warm-up loop, reseeds `Xoshiro(1)`
fresh on every call — the same fixed seed every time — so its 0.5 s wall-clock warm-up window
only ever compiles whichever one of `mc_insert!`/`mc_delete!` that fixed seed's coin flip picks.
`bench/gpu/units_overhead_bench.jl`'s own header independently documents both failure modes (a
closure over non-`const` top-level globals, and this exact missing-branch-compile trap) and
measures the second one inflating a genuinely ~167 µs/call cost to a uniform 1.9-3.2 ms/call
across every sample. `exchange_bench.jl`'s numbers (12.8-18.7 ms/call, an order of magnitude
above the table below) are consistent with carrying the same artifact. Rather than re-measure
that script, the table below uses `bench/gpu/exchange_workgroup_bench.jl` instead, which builds
its entire timed closure from one function's (`run_one`) local, typed arguments and explicitly
pre-compiles both `mc_insert!` and `mc_delete!` before any warm-up call — the pattern
`units_overhead_bench.jl` converged on. Its nsys=1/64/256 numbers are already committed
(`pureadsorb_exchange_workgroup_*_after_*.json`); nsys=8 (kUPS's own GCMC ceiling, below) was
added here with the same script, same card, same day, RUBTAK 3×3×3 + CO2, 10 initial
guests/chain, capacity 40, fugacity 2e4 Pa:

| Precision | Chains | Insert (µs/move) | Delete (µs/move) | Mean exchange (µs/move) | Ratio to kUPS (387.6 µs/move) |
|---|---|---|---|---|---|
| Float64 | 1   | 201.4 | 139.5 | 170.5 | 2.3× |
| Float64 | 8   | 38.4  | 24.2  | 31.3  | 12.4× |
| Float64 | 64  | 12.8  | 7.6   | 10.2  | 38.0× |
| Float64 | 256 | 9.9   | 6.3   | 8.1   | 47.9× |
| Float32 | 1   | 155.8 | 103.4 | 129.6 | 3.0× |
| Float32 | 8   | 25.3  | 16.8  | 21.1  | 18.4× |
| Float32 | 64  | 3.2   | 1.9   | 2.6   | 150.9× |
| Float32 | 256 | 1.2   | 0.7   | 0.9   | 409.6× |

"Chains" above is `nsys`; the µs/move columns are each row's own `mc_insert!`/`mc_delete!`
per-call cost divided by `nsys`, since one call advances every chain in the batch by one move.
The nsys=1/8 rows are `pureadsorb_exchange_workgroup_neuromancer4070_cuda_{f64,f32}_task10_20260927_9917bf5.json`
(this run); nsys=64/256 are the already-committed
`pureadsorb_exchange_workgroup_neuromancer_cuda_{f64,f32}_after_20260927_f4a0503.json` — a
different commit and a slightly different `PA_HOST` string (the earlier run left `PA_HOST`
unset), so the nsys=1 mean exchange cost above (170.5 µs Float64, 129.6 µs Float32) differs from
that file's own nsys=1 mean (161.4 µs Float64, 132.2 µs Float32) by a few percent — run-to-run
noise of the same scale `units_overhead_bench.jl`'s own repeated-measurement note already
documents for this kernel, not a change in `mc_insert!`/`mc_delete!` themselves
(`bench/results/README.md`'s task 10 section has the commit-history detail).

**The exchange advantage over kUPS is real but much smaller than NVT's, and the batched rows
above must not be read as contradicting that.** At one chain — the only batch size directly
comparable to kUPS's own single-system rate without any batching helping either code — PureAdsorb
is 2.3-3.0× kUPS, not the 36× (Float64, 1,024 chains) the NVT table above reaches. The reason is
structural, not incidental: an NVT translation reuses `host_energy`'s cached guest-host term and
only needs `ΔS(k)` for the one moved guest, while an insertion has no prior pose to cache against
and must sum a brand-new guest's interaction against every host atom (`insertion_energy`'s full
scan) plus the full k-vector reciprocal sum from scratch — `docs/src/theory.md`'s "Guest–guest
energy" and "The running structure factor" sections describe the cache NVT moves get and
insertion cannot. The batched rows (38-48× at Float64, up to 410× at Float32) show PureAdsorb's
own batching benefit, which is real, but kUPS's GCMC ceiling of 8 chains (below) means no
same-batch-size comparison beyond nsys=8 is possible against kUPS at all — those larger-batch
rows are PureAdsorb against itself, included for context, not part of the head-to-head ratio.

## A GCMC isotherm: CO2 in RUBTAK 3x3x3

`run_isotherm!` (`src/isotherm.jl`) builds one batch of 50 log-spaced pressure points (100 Pa to
1e5 Pa) times 4 replicas — 200 systems, one shared framework — and runs 16,000 cycles of 20 move
attempts (10,000 warmup + 6,000 production) as a single GCMC call. Build time is 0.56 s
(framework deduplication keeps it close to the 0.38 s of a single-system build); the run itself
takes 769 s.

![CO2 in RUBTAK 3x3x3 isotherm: loading vs pressure](assets/isotherm_co2_rubtak.png)

Loading rises at every point, from 0.41 guests at 100 Pa to 146.9 guests at 1e5 Pa:
Henry-linear (`loading/pressure` flat at 0.0038-0.0041 guests/Pa) over the bottom six points, and
sub-linear (falling to 0.0015-0.0020 guests/Pa) over the top six. The curve is still rising at
1e5 Pa; it does not reach a plateau in this pressure range. The batch-wide capacity (200) is never
reached: the worst-case occupancy across all 50 pressures is 169/200 (85%), at the highest
pressure. The highest-pressure loadings depend on the run length: a 7,000-cycle run of the same
batch (2,000 warmup) gives 132.7 ± 2.8 guests at 1e5 Pa, and a 700-cycle run (200 warmup) gives
68.6 ± 3.8, against 146.9 ± 2.3 from the 16,000-cycle run; at 4.9e4 Pa the 7,000- and
16,000-cycle runs give 100.3 ± 1.8 and 101.0 ± 3.6. Full detail is in
`bench/results/README.md`'s "A real isotherm" section; the source data is
`bench/results/pureadsorb_isotherm_co2_rubtak_neuromancer_cuda_f64_20261217_deee2b5_n16000.json`.

## GCMC memory

kUPS batches a GCMC chain's state across all `nsys` systems into one compiled step, same as its
NVT/Widom cases above, but a GCMC batch additionally reserves `max_num_adsorbates` buffer slots
per system (auto-estimated from the ideal-gas reservoir occupancy), so its memory ceiling is
worse than either of those: `bench/run_kups_gcmc.sh nscale` runs `nsys ∈ {1, 2, 4, 8}`
successfully on this 12 GiB card and fails at `nsys=16` requesting 13.18 GiB — **8 systems**,
against 32 for kUPS's own NVT case and no failure at all for PureAdsorb's own Widom case on this
card (both established above). Treating that 13.18 GiB request as the whole 16-system batch
(consistent with "the batched-state allocation itself doubles with `nsys`", established in the
Widom "Memory" section above) gives kUPS's own per-system footprint as roughly
13.18 GiB / 16 ≈ 885 MB.

PureAdsorb's own per-system device footprint is a `SystemState`'s own arrays — computed
analytically from field lengths and element sizes, the same pattern the Widom "Memory" section
above uses for `FrameworkBatch`'s per-framework footprint — at the isotherm run's own capacity
(200) and RUBTAK 3×3×3's full k-vector table (`fullk = true`, required once any guest is
present, nk = 4587):

| Precision | Bytes/system | kUPS bytes/system (estimate) | Ratio |
|---|---|---|---|
| Float64 | 122,952 (120.1 KiB) | ≈885 MB | ≈7,200× less |
| Float32 | 61,500 (60.1 KiB) | ≈885 MB (kUPS forces float64) | ≈14,400× less |

`Sk` and `sk_abs_accum` — sized by the full k-vector table, not `capacity` — are most of this:
4587 k-vectors × (`Complex{F}` + `F`) is 110,088 B of the 122,952 B Float64 total. This is why
PureAdsorb runs the whole 200-system isotherm above without difficulty on the same card where
kUPS's own GCMC case fails at 16: `bench/gpu/gcmc_memory_bench.jl`,
`bench/results/pureadsorb_gcmc_memory_neuromancer_20260927_9917bf5.json`.

## Binary GCMC throughput vs kUPS v1.1.0, RTX 4070 12 GB

CO2/N2 15/85 in RUBTAK 3×3×3 at 298.15 K and 1 bar, `k_ij = 0`, Float64, the case in
`bench/kups_mixture_co2_n2_rubtak.yaml` (the same inputs as the CO2/N2 row of the binary GCMC
validation in `docs/src/validation.md`). Both codes run `nsys` identical chains with kUPS's default
move mix (half exchange, the rest translation, rotation and reinsertion), no warmup, no energy audit,
and a cycle of exactly 200 steps (PureAdsorb `cycle_length = 200`, kUPS `min_cycle_length = 200`, which exceeds every occupancy). Wall time
against cycle count is a line; its slope is the cost of one cycle and its intercept absorbs process
start-up, compilation and per-call setup. PureAdsorb's points are one timed `run_gcmc!` call each
after a compile run (400, 1600 and 3200 cycles,
`pureadsorb_mixture_gcmc_throughput_neuromancer4070_cuda_f64_20261217_deee2b5.json`); kUPS's are
whole-process wall times (400, 1600 and 3200 cycles at 1 framework, 400, 1000 and 2000 at 8,
`kups_mixture_co2_n2_nscale{1,8}_neuromancer4070_f64_20261217.json`, kUPS commit `7bbe7f7`). One run
per point; the table is each file's own `fit` entry. PureAdsorb is commit `deee2b5`.

| Frameworks | kUPS v1.1.0 (chain-steps/s) | PureAdsorb (chain-steps/s) | Ratio |
|---|---|---|---|
| 1 | 4,235 | 3,632 | 0.86× |
| 8 | 15,761 | 21,047 | 1.34× |

A chain-step is one attempted move of one system. The per-cycle slopes are 0.0472 s (kUPS) and
0.0551 s (PureAdsorb) at one framework, 0.1015 s and 0.0760 s at eight.

The cost of a 200-step cycle is the same under the occupancy-sized and the fixed cycle rule: a two-point fit (400 and
1600 cycles, one framework) with the commit before the fixed-length change (`3ff22cf`) gives 3,652
chain-steps/s and with `deee2b5` 3,647 (`pureadsorb_mixture_gcmc_throughput_neuromancer4070_ab_cuda_f64_20261217_{3ff22cf,deee2b5}.json`),
and a second two-point fit of `deee2b5` gives 3,602
(`..._20261217_deee2b5_repeat1.json`).

## Reproducing

```bash
# kUPS v1.1.0 timing (needs a kUPS checkout outside this repo at commit 7bbe7f7, tag v1.1.0)
KUPS=~/src/kups-v1.1.0 PA_HOST=neuromancer4070 bench/run_headtohead.sh

# PureAdsorb, at the current commit
julia --project=bench/gpu -e 'using Pkg; Pkg.instantiate()'
PA_HOST=neuromancer4070 PA_COMMIT=$(git rev-parse --short HEAD) PA_BACKEND=cuda PA_PRECISION=f64 julia --project=bench/gpu bench/widom_bench.jl
PA_HOST=neuromancer4070 PA_COMMIT=$(git rev-parse --short HEAD) PA_BACKEND=cuda PA_PRECISION=f32 julia --project=bench/gpu bench/widom_bench.jl

# R9700, on galen: same script, ROCm backend
PA_COMMIT=$(git rev-parse --short HEAD) PA_BACKEND=rocm PA_PRECISION=f64 julia --project=bench/gpu bench/widom_bench.jl
PA_COMMIT=$(git rev-parse --short HEAD) PA_BACKEND=rocm PA_PRECISION=f32 julia --project=bench/gpu bench/widom_bench.jl

# Apple M6, on brutus: CPU reference, then the Metal backend (Float32 only)
julia --project=bench/metal -e 'using Pkg; Pkg.instantiate()'
julia --project=bench/metal bench/widom_bench.jl
PA_BACKEND=metal PA_PRECISION=f32 julia --project=bench/metal bench/widom_bench.jl

# Regenerate the figure above from the committed JSON only
julia --project=bench bench/plot_headtohead.jl
PA_PLOT_OUT=docs/src/assets/widom_vs_kups.png julia --project=bench bench/plot_headtohead.jl

# NVT (mc_step!) chain-count sweep, PureAdsorb
PA_HOST=neuromancer4070 PA_BACKEND=cuda PA_PRECISION=f64 julia --project=bench/gpu bench/mc_step_bench.jl
PA_HOST=neuromancer4070 PA_BACKEND=cuda PA_PRECISION=f32 julia --project=bench/gpu bench/mc_step_bench.jl

# NVT reference, kUPS (needs a kUPS checkout outside this repo, at commit e183c9a, the version these sections were measured against)
KUPS=~/src/kups PA_HOST=neuromancer4070 bench/run_kups_nvt.sh timing
KUPS=~/src/kups PA_HOST=neuromancer4070 bench/run_kups_nvt.sh nscale

# Regenerate the NVT figure above from the committed JSON only
julia --project=bench bench/plot_nvt_vs_kups.jl
PA_PLOT_OUT=docs/src/assets/nvt_vs_kups.png julia --project=bench bench/plot_nvt_vs_kups.jl

# GCMC exchange move cost, PureAdsorb (add PA_NSYS_LIST="1,8" to reproduce the kUPS-comparable rows)
PA_HOST=neuromancer4070 PA_BACKEND=cuda PA_PRECISION=f64 PA_NSYS_LIST="1,8" julia --project=bench/gpu bench/gpu/exchange_workgroup_bench.jl
PA_HOST=neuromancer4070 PA_BACKEND=cuda PA_PRECISION=f32 PA_NSYS_LIST="1,8" julia --project=bench/gpu bench/gpu/exchange_workgroup_bench.jl

# kUPS GCMC memory ceiling (needs a kUPS checkout outside this repo, at commit e183c9a, the version these sections were measured against)
KUPS=~/src/kups PA_HOST=neuromancer4070 bench/run_kups_gcmc.sh nscale 200 64

# Binary GCMC throughput: kUPS v1.1.0 (checkout at commit 7bbe7f7), then PureAdsorb
KUPS=~/src/kups-v1.1.0 PA_HOST=neuromancer4070 bench/run_kups_mixture.sh nscale co2_n2 1
KUPS_CYCLES="400 1000 2000" KUPS=~/src/kups-v1.1.0 PA_HOST=neuromancer4070 bench/run_kups_mixture.sh nscale co2_n2 8
PA_HOST=neuromancer4070 julia --project=bench/gpu bench/gpu/mixture_gcmc_bench.jl

# PureAdsorb's own per-system GCMC memory footprint (no GPU needed)
julia --project=bench/gpu bench/gpu/gcmc_memory_bench.jl

# The isotherm (Milestone C task 6); regenerating the run itself needs the RTX 4070 and ~13 minutes
PA_HOST=neuromancer4070 PA_BACKEND=cuda PA_PRECISION=f64 PA_NWARMUP=10000 PA_NPRODUCTION=6000 julia --project=bench/gpu bench/gpu/isotherm_bench.jl

# Regenerate the isotherm figure above from the committed JSON only
julia --project=bench bench/plot_isotherm.jl
PA_PLOT_OUT=docs/src/assets/isotherm_co2_rubtak.png julia --project=bench bench/plot_isotherm.jl
```

See `bench/results/README.md` for every other measurement recorded in this repository (CPU and
AMD Radeon AI PRO R9700 throughput, batch-size and run-length scaling, per-configuration
history, and the RTX 3050's own head-to-head numbers), and `docs/src/validation.md` for the
accuracy comparison against kUPS.
