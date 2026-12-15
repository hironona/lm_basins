#!/usr/bin/env bash
# Jacobian spectra (spectrum_compute.py + spectrum_plot.py) for the sensitivity maps of run_models.sh, plus random-init
# controls for GPT-2 and Pythia, then the cross-run band-count figures. Run from the project root after run_models.sh:
#   bash experiments/plateau_plane/run_spectra.sh
set -u
OUT=outputs/plateau_plane
MAPS=(
  "gpt2 64"
  "pythia-160m 64"
  "Qwen/Qwen3-0.6B 44"
  "meta-llama/Llama-3.2-1B 36"
)
results=()
for spec in "${MAPS[@]}"; do
  read -r model res <<< "$spec"
  extra=()
  if [ "$model" = "meta-llama/Llama-3.2-1B" ]; then extra=(--set spectrum.n_low=5 spectrum.n_high=5); fi  # < 10 min
  for stem in The_house_is_big_large_in I_hate_politics_political_myself; do
    map="$OUT/$model/${stem}__layer0_spherical_res${res}.pt"
    start=$(date +%s)
    uv run python experiments/plateau_plane/spectrum_compute.py "$map" ${extra[@]+"${extra[@]}"} 2>&1 | grep -E "saved|Error" || true
    echo "  $model $stem: $(( $(date +%s) - start ))s"
    results+=("${map%.pt}_spectrum.pt")
    if [ "$model" = gpt2 ] || [ "$model" = pythia-160m ]; then
      uv run python experiments/plateau_plane/spectrum_compute.py "$map" --random-init 2>&1 | grep -E "saved|Error" || true
      results+=("${map%.pt}_spectrum_randinit.pt")
    fi
  done
done
uv run python experiments/plateau_plane/spectrum_plot.py "${results[@]}" --bands "$OUT/spectrum_bands.png" \
  --layer-bands "$OUT/spectrum_layer_bands.png"
