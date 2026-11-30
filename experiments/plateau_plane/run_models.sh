#!/usr/bin/env bash
# Sensitivity maps (compute.py + plot.py) for several models and both prompts. Run from the project root:
#   bash experiments/plateau_plane/run_models.sh
# Resolutions keep each run under ~10 min on a laptop CPU (16 Hutchinson probes per point).
set -u
RUNS=(
  "gpt2 64"
  "pythia-160m 64"
  "Qwen/Qwen3-0.6B 44"
  "meta-llama/Llama-3.2-1B 36"
)
for spec in "${RUNS[@]}"; do
  read -r model res <<< "$spec"
  for prompt in house hate; do
    if [ "$prompt" = house ]; then extra=(); else extra=('prefix="I hate"' 'words=[politics, political, myself]'); fi
    start=$(date +%s)
    out=$(uv run python experiments/plateau_plane/compute.py --set "model=$model" "resolution=$res" jacobian_probes=16 \
          ${extra[@]+"${extra[@]}"} 2>&1 | grep -E "saved|Error|assert" | tail -2)
    echo "$model $prompt res$res: $(( $(date +%s) - start ))s :: $out"
    file=$(echo "$out" | sed -n 's/^saved //p')
    if [ -n "$file" ]; then uv run python experiments/plateau_plane/plot.py "$file" 2>&1 | grep -E "Error" || true; fi
  done
done
