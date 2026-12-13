#!/usr/bin/env bash
# Unified evaluation for either pipeline.
#
# Usage:
#   export JUDGE_URL=https://api.example.com/v1
#   export JUDGE_KEY=sk-...
#   bash scripts/run_evaluate.sh <experiment_name> [human_graph_path]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EXP="${1:?usage: bash scripts/run_evaluate.sh <experiment_name> [human_graph_path]}"
HUMAN_GRAPH="${2:-input/math/math_human_ano_graph.json}"

python evaluate/main.py \
  --experiment_name "$EXP" \
  --process_dir process \
  --output_dir output \
  --result_dir evaluate/result \
  --eval_mode pipeline \
  --human_graph_path "$HUMAN_GRAPH" \
  --llm_graph_path "process/${EXP}/graph/graph.json" \
  --threshold 0.4 \
  --run_question true \
  --run_relevance true \
  --run_alignment true \
  --run_graph true \
  --run_pearson true \
  --run_token_efficiency true \
  --run_correctness true \
  --run_diversity true \
  --run_human false \
  --rubric_path input/math/math-human-rubric.txt \
  --judge_url "${JUDGE_URL:-}" \
  --judge_key "${JUDGE_KEY:-}" \
  --judge_model "${JUDGE_MODEL:-deepseek-chat}" \
  --human_url "${JUDGE_URL:-}" \
  --human_key "${JUDGE_KEY:-}" \
  --human_model "${JUDGE_MODEL:-deepseek-chat}" \
  --correctness_workers 10 \
  --human_workers 10
