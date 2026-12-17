# PureAdsorb

PureAdsorb computes gas adsorption properties of porous crystals by batched Widom
test-particle insertion, on CPU or GPU through KernelAbstractions.jl, in pure Julia. Given a
batch of host frameworks, a rigid guest molecule and a Lennard-Jones + Ewald force field, it
reports the excess chemical potential, Henry coefficient and zero-loading isosteric heat of
adsorption, each with a standard error. Two [`KernelAbstractions`](https://github.com/JuliaGPU/KernelAbstractions.jl)
kernels — a hard-core rejection test, then the energy on the survivors — run unchanged on the
CPU, on NVIDIA GPUs (CUDA.jl) and on AMD GPUs (AMDGPU.jl). A batch of independent chains can also
sample the canonical (NVT) ensemble at fixed guest count by Metropolis Monte Carlo, with Widom
insertion carried along the chain to reach finite-loading chemical potentials, or the grand
canonical (μVT) ensemble by [`run_gcmc!`](@ref), where the guest count itself fluctuates at fixed
fugacity — the ensemble an adsorption **isotherm** actually asks for. [`run_isotherm!`](@ref)
sweeps a batch of pressure points and replicas in one call, reporting loading, energy and the
fluctuation isosteric heat of adsorption against pressure.

PureAdsorb reproduces the conventions of [kUPS](https://github.com/cusp-ai-oss/kups)
(kUPS v1.1.0, commit `7bbe7f7`, for the timings; commit `e183c9a` for the RUBTAK + CO2 reference
values, where the two versions are labeled), CuspAI's Widom/Monte Carlo engine, so results from the two codes compare
directly: the same energy decomposition, the same Ewald parameter selection, and the same
input file formats. See [Validation](validation.md) for the cross-code comparison.

## Input formats

- **Host structure**: a P1 CIF file with an `_atom_site_charge` column carrying partial
  charges (required — [`read_cif`](@ref)). Other space groups and CIFs without charges are
  rejected.
- **Force field**: a kUPS-style YAML file listing per-type Lennard-Jones `[σ, ε]` (Å, eV)
  under `parameters`, plus `cutoff` and `tail_correction` ([`read_forcefield`](@ref)).
- **Guest**: a kUPS-style YAML file giving site `positions`, `symbols`, `charges` and the
  critical constants of the rigid guest molecule ([`read_guest`](@ref)).

## Installation

PureAdsorb is not registered. Add it by path:

```julia
using Pkg
Pkg.develop(path = "/path/to/PureAdsorb.jl")
```

or, in a project's `Project.toml`:

```toml
[sources]
PureAdsorb = {path = "/path/to/PureAdsorb.jl"}
```

## Usage

```julia
fw    = read_cif("RUBTAK.cif")                       # P1 CIF with partial charges
ff    = read_forcefield("trappe.yaml")
co2   = read_guest("co2.yaml", ff)
batch = FrameworkBatch([replicate(fw, (3, 3, 3))], ff, co2, EwaldParams(cutoff = 12.0, precision = 1e-6))
res   = widom(batch, co2; T = 298.15, ninsert = 1_000_000, seed = 42)
# res   = widom(batch, co2; T = 298.15, ninsert = 1_000_000, seed = 42, backend = CUDABackend())
res[1].K_H, res[1].mu_ex, res[1].q_st, res[1].K_H_err
```

## Where it runs

| Host | Hardware | Backend |
|---|---|---|
| any | CPU | KernelAbstractions CPU backend |
| galen | AMD Radeon AI PRO R9700 (ROCm) | AMDGPU.jl |
| neuromancer | NVIDIA GeForce RTX 4070 12 GB (USB4 eGPU) | CUDA.jl |
| brutus | Apple M6 (Metal, Float32 only — Apple GPUs have no double precision) | Metal.jl |

See [Theory](theory.md) for the physics, [Design](design.md) for the architecture,
[Validation](validation.md) for the test oracles and the kUPS comparison, and
[Benchmarks](benchmarks.md) for the Widom insertion rate against kUPS on the same GPU, and on a
larger card.
