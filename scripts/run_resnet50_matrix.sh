#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p reports
log="reports/resnet50-matrix.log"
printf 'task=resnet50 max_architecture_calls=8 wall_seconds=240 seeds=0,1,2\n' > "$log"
for mode in random ga bo adaptive; do
  for seed in 0 1 2; do
    printf '\n=== mode=%s seed=%s ===\n' "$mode" "$seed" | tee -a "$log"
    bash run.sh run --workload resnet50 --mode "$mode" --seed "$seed" \
      --max-evals 8 --wall-seconds 240 >> "$log" 2>&1
    rc=$?
    printf 'exit_code=%s\n' "$rc" | tee -a "$log"
  done
done
bash run.sh report
