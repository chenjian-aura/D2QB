#!/usr/bin/env bash
# D2QB method: document -> knowledge graph -> IRD tuple planning -> memory-guided generation.
#
# Usage:
#   cp d2qb/settings.example.json d2qb/settings.json   # then fill in your API key
#   bash scripts/run_d2qb.sh [TUPLE_SIZE] [EXPERIMENT_NAME]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TUPLE_SIZE="${1:-2}"
DOC="input/math/linear_algribra_duke.txt"
if [[ ! -f "$DOC" ]]; then
  echo "Missing $DOC. See prepare_data.md for how to prepare the source documents." >&2
  exit 1
fi

EXPERIMENT_NAME="${2:-method-tuple${TUPLE_SIZE}}"

python d2qb/main.py \
  --input_file_path "$DOC" \
  --request_file input/math/math_pedagogical_requirements.txt \
  --config_file d2qb/settings.json \
  --experiment_name "$EXPERIMENT_NAME" \
  --analyze_system true \
  --reader_system true \
  --propose_system true \
  --generate_system true \
  --question_multiplier 2 \
  --threshold 0.4 \
  --related_selection_mode top_p_llm_selection \
  --knowledge_tuple_size "$TUPLE_SIZE"
