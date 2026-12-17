#!/usr/bin/env bash
# Runs the kUPS v1.1.0 reference for the binary GCMC cases bench/kups_mixture_{co2_n2,co2_ch4}_rubtak.yaml
# and for the binary GCMC throughput comparison. PureAdsorb never calls this script; kUPS is a
# checkout outside this repo with its own `uv` environment, used only as an external reference.
#
#   main <case>             -- runs the case's yaml unchanged, then a zero-guest NVT run of the same host
#                              (kUPS reports the full system energy including the host-host term, which
#                              PureAdsorb never computes), and writes per-species loading and energy.
#                              KUPS_SEED overrides the yaml seed and suffixes the output name.
#   nscale <case> <nsys>    -- times the case with `nsys` identical hosts, no warmup, a fixed 200-step
#                              cycle (min_cycle_length 200 exceeds any occupancy), at several cycle counts (KUPS_CYCLES, default "400 1600 3200").
#                              The marginal cost per cycle is the slope of wall time against cycle count,
#                              which removes process start-up and compilation.
#
# Usage: KUPS=~/src/kups-v1.1.0 PA_HOST=neuromancer4070 bench/run_kups_mixture.sh main co2_n2
#        KUPS=~/src/kups-v1.1.0 PA_HOST=neuromancer4070 bench/run_kups_mixture.sh nscale co2_n2 8
set -uo pipefail

KUPS="${KUPS:-$HOME/src/kups-v1.1.0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATE="$(date +%Y%m%d)"
HOST="${PA_HOST:-$(hostname)}"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
KUPS_COMMIT="$(git -C "$KUPS" rev-parse HEAD)"
mode="${1:?mode: main|nscale}"
case_name="${2:?case: co2_n2|co2_ch4}"
YAML="$HERE/kups_mixture_${case_name}_rubtak.yaml"
[ -f "$YAML" ] || { echo "no such case: $YAML" >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Writes one analyzed result as JSON: per-species loading and the total energy (eV), each with its
# standard error and block count from kUPS's own `analyze_mcmc_file`. The analysis process enables
# 64-bit floats itself: only kUPS's simulation entry points do.
analyze_to_json() {
    ( cd "$KUPS" && JULIA_GUARD=off uv run python -c "
import json
import jax
jax.config.update('jax_enable_x64', True)
from kups.application.mcmc.analysis import analyze_mcmc_file
from kups.core.units.catalog import eV
r = analyze_mcmc_file('$1')[0]
print(json.dumps({'energy': {'mean': float(r.energy.mean.to(eV)), 'sem': float(r.energy.sem.to(eV)), 'n_blocks': int(r.energy.n_blocks)},
                  'loading': {'mean': [float(x) for x in r.loading.mean], 'sem': [float(x) for x in r.loading.sem], 'n_blocks': int(r.loading.n_blocks)}}))
" )
}

# Writes a copy of the case yaml to $WORK with `nsys` hosts and the given run settings.
make_yaml() {
    local out="$1" nsys="$2" cycles="$3" warmup="$4" mincycle="$5"; shift 5
    local host_line
    awk -v newseed="${KUPS_SEED:-}" -v nsys="$nsys" -v out="$WORK/out.h5" -v cycles="$cycles" -v warmup="$warmup" -v minc="$mincycle" '
        /^hosts:/ {print; inhosts=1; next}
        inhosts && /^  - cif_file/ {block=$0; collecting=1; next}
        inhosts && collecting && /^    / {block=block "\n" $0; next}
        inhosts && collecting && !/^    / {for (i=0;i<nsys;i++) print block; collecting=0; inhosts=0}
        /out_file:/ {print "  out_file: " out; next}
        /num_cycles:/ {print "  num_cycles: " cycles; next}
        /num_warmup_cycles:/ {print "  num_warmup_cycles: " warmup; next}
        /min_cycle_length:/ {print "  min_cycle_length: " minc; next}
        /^  seed:/ && newseed != "" {print "  seed: " newseed; next}
        {print}' "$YAML" > "$out"
    for extra in "$@"; do echo "  $extra" >> "$out"; done
}

run_kups() {
    ( cd "$KUPS" && JULIA_GUARD=off uv run kups_mcmc_rigid "$1" ) > "$2" 2>&1
}

if [ "$mode" = "main" ]; then
    OUT="$HERE/results/kups_mixture_${case_name}_${HOST}_f64_${DATE}${KUPS_SEED:+_seed$KUPS_SEED}.json"
    make_yaml "$WORK/main.yaml" 1 10000 1000 20
    t0=$(date +%s.%N); run_kups "$WORK/main.yaml" "$WORK/main.log"; status=$?; t1=$(date +%s.%N)
    if [ $status -ne 0 ] && ! grep -q "Done\.$" "$WORK/main.log"; then tail -n 40 "$WORK/main.log" >&2; exit 1; fi
    main_json="$(analyze_to_json "$WORK/out.h5")"
    rm -f "$WORK/out.h5"
    make_yaml "$WORK/base.yaml" 1 100 0 1 "translation_prob: 1" "rotation_prob: 0" "reinsertion_prob: 0" "exchange_prob: 0"
    run_kups "$WORK/base.yaml" "$WORK/base.log"; status=$?
    if [ $status -ne 0 ] && ! grep -q "Done\.$" "$WORK/base.log"; then tail -n 40 "$WORK/base.log" >&2; exit 1; fi
    base_json="$(analyze_to_json "$WORK/out.h5")"
    jq -n --arg host "$HOST" --arg gpu "$GPU_NAME" --arg kups_commit "$KUPS_COMMIT" --arg date "$(date -Iseconds)" \
        --arg case "$case_name" --arg wall "$(echo "$t1 - $t0" | bc)" --argjson main "$main_json" --argjson baseline "$base_json" \
        '{meta: {host: $host, gpu: $gpu, backend: "kups-jax", precision: "f64", kups_commit: $kups_commit, date: $date, case: $case,
                 config: "bench/kups_mixture_\($case)_rubtak.yaml unchanged: RUBTAK 3x3x3, 298.15 K, 1e5 Pa, k_ij = 0, default move weights, 1000 warmup + 10000 cycles, min_cycle_length 20, seed 42",
                 baseline_config: "same host, zero guests, translation moves only, 100 cycles: the host-host energy kUPS includes in every energy",
                 main_wall_s: ($wall | tonumber)},
          main: $main, baseline: $baseline}' > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
    echo "wrote $OUT"
elif [ "$mode" = "nscale" ]; then
    NSYS="${3:?nsys}"
    OUT="$HERE/results/kups_mixture_${case_name}_nscale${NSYS}_${HOST}_f64_${DATE}.json"
    samples=()
    for cycles in ${KUPS_CYCLES:-400 1600 3200}; do
        make_yaml "$WORK/n.yaml" "$NSYS" "$cycles" 0 200
        t0=$(date +%s.%N); run_kups "$WORK/n.yaml" "$WORK/n.log"; status=$?; t1=$(date +%s.%N)
        if [ $status -ne 0 ] && ! grep -q "Done\.$" "$WORK/n.log"; then tail -n 40 "$WORK/n.log" >&2; exit 1; fi
        wall=$(echo "$t1 - $t0" | bc)
        echo "nsys=$NSYS cycles=$cycles wall=${wall}s"
        samples+=("{\"nsys\":$NSYS,\"cycles\":$cycles,\"wall_s\":$wall}")
    done
    samples_json="$(printf '%s,' "${samples[@]}")"; samples_json="[${samples_json%,}]"
    jq -n --arg host "$HOST" --arg gpu "$GPU_NAME" --arg kups_commit "$KUPS_COMMIT" --arg date "$(date -Iseconds)" \
        --arg case "$case_name" --argjson samples "$samples_json" \
        '{meta: {host: $host, gpu: $gpu, backend: "kups-jax", precision: "f64", kups_commit: $kups_commit, date: $date, case: $case,
                 config: "bench/kups_mixture_\($case)_rubtak.yaml with nsys identical hosts, no warmup, min_cycle_length 200 (every cycle is 200 steps of the default move mix)"},
          samples: $samples}' | jq -f "$HERE/kups_fit.jq" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
    echo "wrote $OUT"
else
    echo "unknown mode: $mode" >&2; exit 1
fi
