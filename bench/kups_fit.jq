# Appends the least-squares line (wall time against cycle count) of a `run_kups_mixture.sh nscale` result: the slope is the cost of one 200-step cycle.
. + {fit: (.samples as $s | ($s | length) as $n | ($s | map(.cycles) | add) as $sx | ($s | map(.wall_s) | add) as $sy
  | ($s | map(.cycles * .cycles) | add) as $sxx | ($s | map(.cycles * .wall_s) | add) as $sxy
  | (($n * $sxy - $sx * $sy) / ($n * $sxx - $sx * $sx)) as $slope
  | {nsys: $s[0].nsys, intercept_s: (($sy - $slope * $sx) / $n), s_per_cycle: $slope,
     steps_per_s_per_chain: (200 / $slope), chain_steps_per_s: (200 * $s[0].nsys / $slope)})}
