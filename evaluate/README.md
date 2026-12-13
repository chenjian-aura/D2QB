# Unified evaluation

`evaluate/main.py` evaluates either pipeline from the same process/output
layout. Before metrics run, `preprocess.py` normalizes
`propose/knowledge_pair.json` to `knowledge_pair_eval.json` (adding graph IDs for
the baseline) and rebuilds `log/knowledge_pair_stats.json`.

## Quick start

```bash
export JUDGE_URL=https://api.example.com/v1
export JUDGE_KEY=sk-...
bash scripts/run_evaluate.sh <experiment_name> input/math/math_human_ano_graph.json
```

## Metric toggles

| Flag | Metric |
|---|---|
| `--run_question` + `--run_correctness` | LLM-judged QA and knowledge-combination validity |
| `--run_question` + `--run_diversity` | Self-BLEU, semantic diversity, KCS, pair-type density |
| `--run_question` + `--run_human` | Rubric alignment |
| `--run_relevance` | Knowledge-pair relevance |
| `--run_alignment` | LLM graph-node alignment |
| `--run_graph` | Graph similarity after alignment |
| `--run_pearson` | Importance vs coverage correlation |
| `--run_token_efficiency` | Tokens per question |

`--sentence_bert_model_path` enables the semantic-embedding diversity metrics;
without it those sub-scores are reported as 0. The model is not shipped.

