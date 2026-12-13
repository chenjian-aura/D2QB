#!/usr/bin/env bash
# LLM baseline: the same document -> graph -> question pipeline without D2QB's
# personalized principles, IRD planning, or memory-guided generation.
#
# Usage:
#   cp baseline/settings.example.json baseline/settings.json   # then fill in your API key
#   bash scripts/run_baseline.sh [COMBINATION_SIZE] [EXPERIMENT_NAME]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

COMBINATION_SIZE="${1:-2}"
DOC="input/math/linear_algribra_duke.txt"
if [[ ! -f "$DOC" ]]; then
  echo "Missing $DOC. See prepare_data.md for how to prepare the source documents." >&2
  exit 1
fi

EXPERIMENT_NAME="${2:-baseline-combine${COMBINATION_SIZE}}"

python baseline/main.py \
  --input_file_path "$DOC" \
  --request_file input/math/math_pedagogical_requirements.txt \
  --config_file baseline/settings.json \
  --experiment_name "$EXPERIMENT_NAME" \
  --run_system1 true \
  --run_system2 true \
  --run_system3 true \
  --question_multiplier 2 \
  --knowledge_pair_total 20 \
  --concurrent_workers 4 \
  --combination_size "$COMBINATION_SIZE"
