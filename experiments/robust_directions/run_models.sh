#!/usr/bin/env bash
# Rays and figures for GPT-2 and Qwen3-0.6B. Run from the project root after prepare_data.py; extra arguments are
# config overrides for every run, e.g. a quick look:  bash experiments/robust_directions/run_models.sh n_contexts=8
set -eu
for spec in "gpt2 64" "Qwen/Qwen3-0.6B 32"; do
  read -r model n <<< "$spec"
  uv run python experiments/robust_directions/compute.py --set "model=$model" "n_contexts=$n" "$@"
done
for dir in outputs/robust_directions/gpt2/*/ outputs/robust_directions/Qwen/Qwen3-0.6B/*/; do
  uv run python experiments/robust_directions/plot.py "$dir"
done
